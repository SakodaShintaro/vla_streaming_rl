# SPDX-License-Identifier: MIT
"""画像と指示の文から行動を出す VLA のネットワーク。

凍結した VLM（``StreamEncoder``）が観測を読んで画像のトークンの表現を作り、学習する射影とトークンを混ぜる
層が状態にして、方策・行動価値・予測のヘッドが読む。学習（リプレイの窓と、``streaming_update`` なら最新の
窓）、推論、LoRA 付きの GDN の層の読みは、それぞれ 1 つの jit した関数にしてある。

``streaming_update`` の LoRA の勾配は、前のティックの読みについて取る。前のティックの LoRA 付きの層の
入力・状態・感度と、そのときの LoRA の重み（1 回前の更新の重み）を残しておき、学習の中で層を読み直して
勾配を取る。値は前のティックで読んだものと同じになる。
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import DictConfig

from vla_streaming_rl.jax_vla import heads, lora_gdn, nn, qwen
from vla_streaming_rl.jax_vla.encoder import StreamEncoder
from vla_streaming_rl.scalar_obs import STATE_SCALAR_INDICES

sg = jax.lax.stop_gradient

_POLICY = "vla_streaming_rl.networks.modules.policy_head."
_VALUE = "vla_streaming_rl.networks.modules.value_head."
_PREDICTION = "vla_streaming_rl.networks.modules.prediction_head."
# config の _target_ と、heads.py での種類の名前
POLICY_KINDS = {_POLICY + "MeanFlowPolicy": "meanflow", _POLICY + "TanhPolicy": "tanh"}
VALUE_KINDS = {
    _VALUE + "TokenActionValueHead": "token",
    _VALUE + "ActionValueHead": "mlp",
    _VALUE + "HypersphericalActionValueHead": "hyperspherical",
}
PREDICTION_KINDS = {
    _PREDICTION + "MeanFlowPredictionHead": "meanflow",
    _PREDICTION + "LatentTDPredictionHead": "latent_td",
}
# 状態のパラメータの分け方。actor の最適化器が持つものと、critic（価値ヘッド）の最適化器が持つもの
ACTOR_KEYS = ("encoder", "policy", "prediction")
CRITIC_KEYS = ("value",)
# 勾配をまとめてクリップする組。方策ヘッドの勾配は残り（エンコーダ・価値ヘッド・予測ヘッド）とは別に
# クリップする。方策ヘッドの補助の損失の勾配が大きくても、critic の勾配まで縮めないように
HEAD_CLIP_KEYS = ("encoder", "value", "prediction")


def policy_config(policy: DictConfig) -> dict:
    kind = POLICY_KINDS[policy._target_]
    cfg = {
        "policy_kind": kind,
        "policy_hidden_dim": policy.hidden_dim,
        "policy_block_num": policy.block_num,
        "policy_sparsity": float(policy.sparsity),
        "policy_detach_state": bool(policy.detach_state),
    }
    if kind == "meanflow":
        cfg.update(
            {
                "denoising_time": float(policy.denoising_time),
                "denoising_steps": policy.denoising_steps,
                "mean_flow_loss_weight": float(policy.mean_flow_loss_weight),
            }
        )
    elif kind == "tanh":
        assert policy.init_temperature > 0.0, policy.init_temperature
        assert policy.temperature_lr > 0.0, policy.temperature_lr
        cfg.update(
            {
                "target_entropy_scale": float(policy.target_entropy_scale),
                "init_temperature": float(policy.init_temperature),
                "temperature_lr": float(policy.temperature_lr),
            }
        )
    else:
        assert False, kind
    return cfg


def value_config(value: DictConfig) -> dict:
    kind = VALUE_KINDS[value._target_]
    assert value.num_bins >= 1, value.num_bins
    cfg = {
        "value_kind": kind,
        "value_hidden_dim": value.hidden_dim,
        "value_block_num": value.block_num,
        "num_bins": value.num_bins,
        "value_detach_state": bool(value.detach_state),
    }
    if kind == "token":
        cfg.update(
            {
                "value_sparsity": float(value.sparsity),
                "value_mixer_layers": value.mixer_layers,
                "value_mixer_heads": value.mixer_heads,
                "value_mixer_layer_scale_init": float(value.mixer_layer_scale_init),
            }
        )
    elif kind == "mlp":
        cfg["value_sparsity"] = float(value.sparsity)
    elif kind == "hyperspherical":
        pass
    else:
        assert False, kind
    return cfg


def prediction_config(prediction: DictConfig, token_dim: int) -> dict:
    kind = PREDICTION_KINDS[prediction._target_]
    cfg = {
        "prediction_kind": kind,
        "intrinsic_reward_weight": float(prediction.intrinsic_reward_weight),
    }
    if kind == "meanflow":
        assert prediction.token_dim == token_dim, (prediction.token_dim, token_dim)
        cfg.update(
            {
                "pred_token_dim": prediction.token_dim,
                "pred_width": prediction.width,
                "pred_block_num": prediction.block_num,
                "pred_heads": prediction.heads,
                "time_mu": float(prediction.time_mu),
                "time_sigma": float(prediction.time_sigma),
                "adaptive_c": float(prediction.adaptive_c),
                "pred_loss_weight": float(prediction.loss_weight),
            }
        )
    elif kind == "latent_td":
        pred_gammas = [float(g) for g in prediction.gammas]
        assert len(pred_gammas) >= 1 and all(0.0 <= g < 1.0 for g in pred_gammas), pred_gammas
        cfg.update(
            {
                "pred_hidden_dim": prediction.predictor_hidden_dim,
                "pred_block_num": prediction.predictor_block_num,
                "detach_predictor": bool(prediction.detach_predictor),
                "pred_gammas": pred_gammas,
                "td_loss_weight": float(prediction.td_loss_weight),
                "idm_loss_weight": float(prediction.idm_loss_weight),
            }
        )
    else:
        assert False, kind
    return cfg


def head_config(args: DictConfig, action_dim: int) -> dict:
    """config の policy_head / value_head / prediction_head と vla から、ヘッドの計算が使う値を集めたもの。"""
    assert args.infer_best_of_n >= 1, args.infer_best_of_n
    return {
        "action_dim": action_dim,
        "token_dim": args.vla.token_dim,
        "gamma": float(args.gamma),
        "multi_gammas": [float(g) for g in args.multi_gammas],
        "critic_loss_weight": float(args.critic_loss_weight),
        "infer_best_of_n": args.infer_best_of_n,
        **policy_config(args.policy_head),
        **value_config(args.value_head),
        **prediction_config(args.prediction_head, args.vla.token_dim),
        "mixer_layers": args.vla.token_mixer_layers,
        "mixer_heads": args.vla.token_mixer_heads,
        "mixer_layer_scale_init": float(args.vla.token_mixer_layer_scale_init),
        # 学習モードか（入力の正規化の統計を、読むたびに進めるか）
        "training": True,
    }


def scalar_frequencies(token_dim: int, min_period: float, max_period: float) -> np.ndarray:
    """スカラーをトークンにする sin/cos の角周波数（周期を対数等間隔にとる）。"""
    periods = np.logspace(math.log10(max_period), math.log10(min_period), token_dim // 2)
    return (2.0 * math.pi / periods).astype(np.float32)


def init_encoder(key: jax.Array, hidden_size: int, tokens_num: int, cfg: dict) -> dict:
    """エンコーダの学習する部分（表現の射影、トークンの位置、トークンを混ぜる層）。"""
    keys = jax.random.split(key, 1 + cfg["mixer_layers"])
    return {
        "state_out_proj": nn.init_linear(keys[0], hidden_size, cfg["token_dim"]),
        "token_position": jnp.zeros((tokens_num, cfg["token_dim"])),
        "token_mixer": [
            nn.init_spatial_block(k, cfg["token_dim"], cfg["mixer_layer_scale_init"])
            for k in keys[1:]
        ],
    }


def to_state(
    p: dict,
    frequencies: jax.Array,
    image: jax.Array,
    actions: jax.Array,
    rewards: jax.Array,
    scalar_obs: jax.Array,
    cfg: dict,
) -> jax.Array:
    """画像のトークンの表現 (B, P, hidden) を射影したものに、同じステップの前の行動 (B, A)、報酬 (B, 1)、
    スカラーの観測 (B, SCALAR_OBS_DIM) をそれぞれトークンにしたものを並べ、トークンを混ぜる層に通して、
    ヘッドが読む状態 (B, state_dim) にする。スカラーは sin/cos の特徴で 1 つずつ ``token_dim`` 幅のトークンに
    する（周期の短い成分は小さい違いを別のベクトルにし、長い成分は大きい値のおおよその位置を表す）。"""
    token_dim = cfg["token_dim"]
    B = image.shape[0]
    projected = nn.linear(p["state_out_proj"], image.astype(jnp.float32))
    action_tokens = nn.fourier_embeds(token_dim, actions)
    reward_token = jnp.broadcast_to(rewards[..., None], (B, 1, token_dim))
    angles = scalar_obs[:, STATE_SCALAR_INDICES, None] * frequencies
    scalar_tokens = jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], -1)
    tokens = jnp.concatenate([projected, action_tokens, reward_token, scalar_tokens], 1)
    tokens = tokens + p["token_position"]
    for block in p["token_mixer"]:
        tokens = nn.spatial_block(block, tokens, cfg["mixer_heads"])
    return tokens.reshape(B, -1)


def head_terms(
    params: dict,
    stats: dict,
    key: jax.Array,
    features: jax.Array,
    state: jax.Array,
    next_state: jax.Array,
    action: jax.Array,
    reward: jax.Array,
    done: jax.Array,
    weights: jax.Array,
    cfg: dict,
):
    """現在の状態（勾配あり）と次の状態、遷移の行動、報酬と終端 (B, 1)、重要度の重み
    (B,) からヘッドの損失。損失、記録、TD 誤差 (B,)、進めたヘッドの状態を返す。"""
    k_next, k_pred, k_actor = jax.random.split(key, 3)
    next_state = sg(next_state)
    # TD の目標は割引率ごとに、その割引率の方策の次の行動で作る。最後が主の割引率の方策の行動で、
    # 状態の予測にはそれを使う
    next_gamma_actions = sg(
        heads.gamma_actions(params["policy"], k_next, next_state, features, cfg)
    )
    next_q, value_stats = heads.gamma_values(
        params["value"], stats["value"], next_state, next_gamma_actions, cfg
    )
    pred_loss, pred_info, intrinsic, prediction_stats = heads.prediction_loss(
        params["prediction"],
        stats["prediction"],
        k_pred,
        state,
        action,
        next_state,
        next_gamma_actions[:, -1],
        cfg,
    )
    # 内発報酬は遷移の報酬に足す。TD の目標にだけ入り、観測の文には入らない
    reward = reward + sg(intrinsic)[:, None]
    gammas = jnp.asarray(heads.gamma_list(cfg["gamma"], cfg["multi_gammas"]), dtype=jnp.float32)
    target = sg(reward + (1 - done) * gammas[None] * next_q)
    critic_loss, critic_info, td_error, value_stats = heads.critic_loss(
        params["value"], value_stats, state, action, target, weights, cfg
    )
    actor_loss, actor_info, policy_stats, value_stats = heads.actor_loss(
        params["policy"],
        params["value"],
        stats["policy"],
        value_stats,
        k_actor,
        state,
        features,
        cfg,
    )
    info = {f"losses/{k}": v for k, v in {**critic_info, **actor_info, **pred_info}.items()}
    loss = cfg["critic_loss_weight"] * critic_loss + actor_loss + pred_loss
    new_stats = {"policy": policy_stats, "value": value_stats, "prediction": prediction_stats}
    return loss, info, td_error, sg(new_stats)


def lora_image(const: dict, lora: list, scale: float, inputs: dict) -> jax.Array:
    """LoRA 付きの GDN の層を、残した入力・状態・感度から読み直した画像のトークンの出力 (P, hidden)。"""
    y, _, _ = lora_gdn.stack_forward(
        const["bases"],
        const["frozen"],
        lora,
        scale,
        inputs["x"],
        inputs["valid"],
        inputs["length"],
        inputs["states"],
        inputs["traces"],
    )
    return y[inputs["image_positions"]]


class JaxVLANetwork:
    """パラメータ・最適化器の状態・ヘッドの統計と、jit した学習・推論・表現の関数を持つ。

    ``represent`` は観測を流れに積んで画像のトークンの表現 (num_positions, hidden_size) を返す
    （``use_lora_gdn`` なら LoRA 付きの GDN の層の出力で、再帰の状態と感度を 1 ティック進める）。"""

    def __init__(
        self,
        *,
        image_shapes: list[tuple[int, ...]],
        action_dim: int,
        args: DictConfig,
        use_lora_gdn: bool,
        seed: int,
    ) -> None:
        vla = args.vla
        self.cfg = head_config(args, action_dim)
        cfg = self.cfg
        self.use_lora_gdn = use_lora_gdn
        lora_start = vla.image_layer_start - vla.num_lora_gdn_layers if use_lora_gdn else None
        if use_lora_gdn:
            assert vla.image_layer_stop == vla.image_layer_start + 1
            assert vla.num_lora_gdn_layers >= 1, vla.num_lora_gdn_layers
        self.encoder = StreamEncoder(
            vla.model_id,
            [tuple(shape) for shape in image_shapes],
            vla.image_layer_start,
            vla.image_layer_stop,
            lora_start,
            vla.stream_window_steps,
            vla.fresh_window_steps,
            vla.max_step_tokens,
            vla.max_prompt_tokens,
            vla.load_in_4bit,
        )
        self.num_positions = self.encoder.num_positions
        self.hidden_size = self.encoder.hidden_size
        tokens_num = self.num_positions + action_dim + 1 + len(STATE_SCALAR_INDICES)
        state_dim = tokens_num * cfg["token_dim"]
        self.frequencies = jnp.asarray(
            scalar_frequencies(cfg["token_dim"], vla.scalar_min_period, vla.scalar_max_period)
        )
        self.gamma_features = jnp.asarray(heads.gamma_features(cfg["gamma"], cfg["multi_gammas"]))

        self.key = jax.random.PRNGKey(seed)
        k_enc, k_policy, k_value, k_pred, k_lora, self.key = jax.random.split(self.key, 6)
        policy, policy_stats = heads.init_policy(k_policy, state_dim, action_dim, cfg)
        value, value_stats = heads.init_value(k_value, state_dim, action_dim, cfg)
        prediction, prediction_stats = heads.init_prediction(k_pred, state_dim, action_dim, cfg)
        self.params = {
            "encoder": init_encoder(k_enc, self.hidden_size, tokens_num, cfg),
            "policy": policy,
            "value": value,
            "prediction": prediction,
        }
        # 勾配では学習しないが学習中に変わる、ヘッドの状態
        self.stats = {"policy": policy_stats, "value": value_stats, "prediction": prediction_stats}

        # LoRA 付きの GDN の層の元の重み（凍結）、凍結した A、学習する LoRA
        self.lora_scale = vla.gdn_lora_alpha / vla.gdn_lora_rank
        self.lora: list[dict] = []
        self.const = {"bases": [], "frozen": []}
        if use_lora_gdn:
            layers = self.encoder.weights["text"]["layers"]
            for index, key in zip(
                range(lora_start, vla.image_layer_start),
                jax.random.split(k_lora, vla.num_lora_gdn_layers),
                strict=True,
            ):
                assert qwen.is_gdn(index), index
                base = lora_gdn.load_base(layers[index])
                lora, frozen = lora_gdn.init_lora(key, base, vla.gdn_lora_rank)
                self.const["bases"].append(base)
                self.const["frozen"].append(frozen)
                self.lora.append(lora)
            self.lora_rank = vla.gdn_lora_rank
            self._reset_gdn()
        # 前のティックの LoRA 付きの層の読み（streaming の勾配を取り直すのに使う）
        self.previous_inputs: dict | None = None
        self.latest_inputs: dict | None = None

        self._infer = jax.jit(lambda *inputs: self._infer_impl(cfg, *inputs))
        self._lora_represent = jax.jit(self._lora_represent_impl)

    # ------------------------------------------------------------ 表現

    def representation_shape(self) -> tuple[int, int]:
        return (self.num_positions, self.hidden_size)

    def _reset_gdn(self) -> None:
        self.gdn_states = [lora_gdn.init_state(base) for base in self.const["bases"]]
        self.traces = [lora_gdn.init_trace(base, self.lora_rank) for base in self.const["bases"]]

    def _lora_represent_impl(self, const, lora, x, valid, length, states, traces, image_positions):
        y, next_states, auxes = lora_gdn.stack_forward(
            const["bases"], const["frozen"], lora, self.lora_scale, x, valid, length, states, traces
        )
        new_traces = [
            lora_gdn.advance_trace(base, frozen, self.lora_scale, trace, aux, S, valid)
            for base, frozen, trace, aux, (S, _) in zip(
                const["bases"], const["frozen"], traces, auxes, states, strict=True
            )
        ]
        return y[image_positions], next_states, new_traces

    def represent(
        self,
        images: list[np.ndarray],
        scalar_obs: np.ndarray,
        prev_action: np.ndarray,
        reward: float,
        instruction: str,
        reset_state: bool,
    ) -> jax.Array:
        out, image_positions, length = self.encoder.represent(
            images, scalar_obs, prev_action, reward, instruction, reset_state
        )
        if not self.use_lora_gdn:
            return out
        if reset_state:
            self._reset_gdn()
        inputs = {
            "x": out,
            "valid": jnp.arange(out.shape[0]) < length,
            "length": jnp.asarray(length, dtype=jnp.int32),
            "states": self.gdn_states,
            "traces": self.traces,
            "image_positions": jnp.asarray(image_positions, dtype=jnp.int32),
            # このティックの読みに使った LoRA の重み。次のティックの学習の勾配はこの重みで取る
            "lora": self.lora,
        }
        image, self.gdn_states, self.traces = self._lora_represent(
            self.const,
            self.lora,
            inputs["x"],
            inputs["valid"],
            inputs["length"],
            inputs["states"],
            inputs["traces"],
            inputs["image_positions"],
        )
        self.previous_inputs = self.latest_inputs
        self.latest_inputs = inputs
        return image

    # ------------------------------------------------------------ 推論

    def _infer_impl(self, cfg, params, value_stats, key, image, action, reward, scalar_obs, warmup):
        state = to_state(
            params["encoder"],
            self.frequencies,
            image[None],
            action[None],
            reward[None],
            scalar_obs[None],
            cfg,
        )
        k_action, k_random = jax.random.split(key)
        # 方策から infer_best_of_n 個の行動を引き、主の割引率（最後）の Q が最大のものを実行する
        candidates_state = jnp.repeat(state, cfg["infer_best_of_n"], axis=0)
        candidates = heads.get_action(
            params["policy"], k_action, candidates_state, self.gamma_features, cfg
        )
        logits, value_stats = heads.value_logits(
            params["value"], value_stats, candidates_state, candidates, cfg
        )
        best = jnp.argmax(heads.to_values(logits, value_stats["ranges"], cfg)[:, -1])
        act = candidates[best]
        random_action = jax.random.uniform(k_random, act.shape) * 2.0 - 1.0
        return jnp.where(warmup, random_action, act), logits[best], state[0], value_stats

    def infer(
        self,
        image: jax.Array,
        action: np.ndarray,
        reward: np.ndarray,
        scalar_obs: np.ndarray,
        warmup: bool,
    ) -> tuple[np.ndarray, dict, jax.Array]:
        """最新のステップの表現と前の行動・報酬（正規化したもの）・スカラーの観測から、行動 (A,)、価値の
        記録、ヘッドが読んだ状態。価値ヘッドが入力の正規化の統計を持つなら、学習モードではここでも進む。"""
        self.key, key = jax.random.split(self.key)
        action, logits, state, self.stats["value"] = self._infer(
            self.params,
            self.stats["value"],
            key,
            image,
            jnp.asarray(action, dtype=jnp.float32),
            jnp.asarray(reward, dtype=jnp.float32),
            jnp.asarray(scalar_obs, dtype=jnp.float32),
            jnp.asarray(warmup),
        )
        action, logits, ranges = jax.device_get((action, logits, self.stats["value"]["ranges"]))
        return action, heads.value_report(logits, ranges, self.cfg), state

    # ------------------------------------------------------------ 学習

    def make_learn(self, actor_opt, critic_opt, lora_opt, max_grad_norm: float):
        """jit した学習の 1 回の更新。``streaming`` が None ならリプレイの窓だけで学ぶ。"""
        cfg = self.cfg
        frequencies = self.frequencies
        features = self.gamma_features
        lora_scale = self.lora_scale

        def window_states(enc, obs, actions, rewards, scalar_obs):
            state = to_state(
                enc, frequencies, obs[:, 0], actions[:, 0], rewards[:, 0], scalar_obs[:, 0], cfg
            )
            next_state = to_state(
                enc, frequencies, obs[:, 1], actions[:, 1], rewards[:, 1], scalar_obs[:, 1], cfg
            )
            return state, sg(next_state)

        def loss_fn(train, stats, key, batch, streaming, const):
            params = train["params"]
            enc = params["encoder"]
            state, next_state = window_states(
                enc, batch["obs"], batch["actions"], batch["rewards"], batch["scalar_obs"]
            )
            action = batch["actions"][:, 1]
            reward = batch["rewards"][:, 1]
            done = batch["dones"][:, 1]
            weights = batch["weights"]
            if streaming is not None:
                # 前のティックの表現を LoRA まで勾配が届くように読み直し、最新の窓を 1 サンプル足す
                image = lora_image(const, train["lora"], lora_scale, streaming["inputs"])
                s_obs = jnp.stack([image, streaming["next_obs"].astype(jnp.float32)])[None]
                s_state, s_next = window_states(
                    enc,
                    s_obs,
                    streaming["actions"][None],
                    streaming["rewards"][None],
                    streaming["scalar_obs"][None],
                )
                state = jnp.concatenate([state, s_state])
                next_state = jnp.concatenate([next_state, s_next])
                action = jnp.concatenate([action, streaming["actions"][None, 1]])
                reward = jnp.concatenate([reward, streaming["rewards"][None, 1]])
                done = jnp.concatenate([done, streaming["dones"][None, 1]])
                weights = jnp.concatenate([weights, jnp.ones(1)])
            loss, info, td_error, new_stats = head_terms(
                params, stats, key, features, state, next_state, action, reward, done, weights, cfg
            )
            return loss, (info, td_error[: batch["weights"].shape[0]], new_stats)

        def split(tree, keys):
            return {k: tree[k] for k in keys}

        def learn(params, lora, opt_state, stats, key, batch, streaming, const):
            train = {"params": params}
            if streaming is not None:
                train["lora"] = streaming["inputs"]["lora"]
            grads, (info, td_error, new_stats) = jax.grad(loss_fn, has_aux=True)(
                train, stats, key, batch, streaming, const
            )
            head_grads, head_norm = nn.clip_by_global_norm(
                split(grads["params"], HEAD_CLIP_KEYS), max_grad_norm
            )
            head_grads["policy"], policy_norm = nn.clip_by_global_norm(
                grads["params"]["policy"], max_grad_norm
            )
            info["losses/head_grad_norm"] = head_norm
            info["losses/policy_grad_norm"] = policy_norm
            new_params = dict(params)
            new_opt_state = dict(opt_state)
            for name, opt, keys in (
                ("actor", actor_opt, ACTOR_KEYS),
                ("critic", critic_opt, CRITIC_KEYS),
            ):
                sub = split(params, keys)
                updates, new_opt_state[name] = opt.update(
                    split(head_grads, keys), opt_state[name], sub
                )
                new_params.update(optax.apply_updates(sub, updates))
            if streaming is not None:
                # LoRA の勾配は 1 回前の重みで取ったもので、今の重みを更新する
                lora_grads, lora_norm = nn.clip_by_global_norm(grads["lora"], max_grad_norm)
                info["losses/lora_grad_norm"] = lora_norm
                updates, new_opt_state["lora"] = lora_opt.update(
                    lora_grads, opt_state["lora"], lora
                )
                lora = optax.apply_updates(lora, updates)
            return new_params, lora, new_opt_state, new_stats, info, td_error

        # パラメータと最適化器の状態と統計はその場で書き換える。LoRA は前のティックの読みが同じ配列を
        # 持っていることがあるので donate しない
        return jax.jit(learn, donate_argnums=(0, 2, 3))

    def parameter_count(self) -> int:
        return sum(x.size for x in jax.tree.leaves((self.params, self.lora)))

    def eval(self) -> None:
        """評価モードにする。推論で、価値ヘッドの入力の正規化の統計を進めなくなる。"""
        cfg = {**self.cfg, "training": False}
        self._infer = jax.jit(lambda *inputs: self._infer_impl(cfg, *inputs))
