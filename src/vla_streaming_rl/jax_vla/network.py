# SPDX-License-Identifier: MIT
"""``VLAActorCriticWithActionValue`` の JAX 版。

凍結した VLM（``StreamEncoder``）が観測を読んで画像のトークンの表現を作り、学習する射影とトークンを混ぜる
層が状態にして、方策・行動価値・予測のヘッドが読む。学習（リプレイの窓と、``streaming_update`` なら最新の
窓）、推論、LoRA 付きの GDN の層の読みは、それぞれ 1 つの jit した関数にしてある。

``streaming_update`` の LoRA の勾配は、PyTorch 版では前のティックの計算グラフから取る。ここでは前の
ティックの LoRA 付きの層の入力・状態・感度と、そのときの LoRA の重み（1 回前の更新の重み）を残しておき、
学習の中で層を読み直して勾配を取る。値は前のティックで読んだものと同じになる。
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import DictConfig

from vla_streaming_rl.jax_vla import heads, lora_gdn, nn, qwen
from vla_streaming_rl.jax_vla.encoder import StreamEncoder
from vla_streaming_rl.networks.modules.vlm_encoder import STATE_SCALAR_INDICES

sg = jax.lax.stop_gradient

DIFFUSION_POLICY_TARGET = "vla_streaming_rl.networks.modules.policy_head.DiffusionPolicy"
MEANFLOW_POLICY_TARGET = "vla_streaming_rl.networks.modules.policy_head.MeanFlowPolicy"
VALUE_TARGET = "vla_streaming_rl.networks.modules.value_head.TokenActionValueHead"
PREDICTION_TARGET = "vla_streaming_rl.networks.modules.prediction_head.MeanFlowPredictionHead"
# 状態のパラメータの分け方。actor の最適化器が持つものと、critic（価値ヘッド）の最適化器が持つもの
ACTOR_KEYS = ("encoder", "policy", "prediction")
CRITIC_KEYS = ("value",)


def head_config(args: DictConfig, action_dim: int) -> dict:
    """config の policy_head / value_head / prediction_head と vla から、ヘッドの計算が使う値を集めたもの。"""
    policy, value, prediction = args.policy_head, args.value_head, args.prediction_head
    if policy._target_ == DIFFUSION_POLICY_TARGET:
        policy_kind, policy_loss_weight = "diffusion", float(policy.dacer_loss_weight)
    elif policy._target_ == MEANFLOW_POLICY_TARGET:
        policy_kind, policy_loss_weight = "meanflow", float(policy.mean_flow_loss_weight)
    else:
        assert False, policy._target_
    assert args.infer_best_of_n >= 1, args.infer_best_of_n
    assert value._target_ == VALUE_TARGET, value._target_
    assert prediction._target_ == PREDICTION_TARGET, prediction._target_
    assert policy.sparsity == 0.0 and value.sparsity == 0.0, (policy.sparsity, value.sparsity)
    assert value.num_bins == 1, value.num_bins
    assert prediction.token_dim == args.vla.token_dim, (prediction.token_dim, args.vla.token_dim)
    return {
        "action_dim": action_dim,
        "token_dim": args.vla.token_dim,
        "gamma": float(args.gamma),
        "multi_gammas": [float(g) for g in args.multi_gammas],
        "critic_loss_weight": float(args.critic_loss_weight),
        "policy_hidden_dim": policy.hidden_dim,
        "policy_block_num": policy.block_num,
        "denoising_time": float(policy.denoising_time),
        "denoising_steps": policy.denoising_steps,
        "policy_kind": policy_kind,
        "policy_loss_weight": policy_loss_weight,
        "infer_best_of_n": args.infer_best_of_n,
        "policy_detach_state": bool(policy.detach_state),
        "value_mixer_layers": value.mixer_layers,
        "value_mixer_heads": value.mixer_heads,
        "value_mixer_layer_scale_init": float(value.mixer_layer_scale_init),
        "value_hidden_dim": value.hidden_dim,
        "value_block_num": value.block_num,
        "value_detach_state": bool(value.detach_state),
        "pred_token_dim": prediction.token_dim,
        "pred_width": prediction.width,
        "pred_block_num": prediction.block_num,
        "pred_heads": prediction.heads,
        "time_mu": float(prediction.time_mu),
        "time_sigma": float(prediction.time_sigma),
        "adaptive_c": float(prediction.adaptive_c),
        "pred_loss_weight": float(prediction.loss_weight),
        "intrinsic_reward_weight": float(prediction.intrinsic_reward_weight),
        "mixer_layers": args.vla.token_mixer_layers,
        "mixer_heads": args.vla.token_mixer_heads,
        "mixer_layer_scale_init": float(args.vla.token_mixer_layer_scale_init),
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
    """``VLMEncoder.to_state``: 画像のトークンの表現 (B, P, hidden) と前の行動 (B, A)、報酬 (B, 1)、
    スカラーの観測 (B, SCALAR_OBS_DIM) から、ヘッドが読む状態 (B, state_dim)。"""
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
    """``_head_terms``: 現在の状態（勾配あり）と次の状態、遷移の行動、報酬と終端 (B, 1)、重要度の重み
    (B,) からヘッドの損失。損失、記録、TD 誤差 (B,)、進めた予測ヘッドの統計を返す。"""
    k_next, k_pred, k_actor = jax.random.split(key, 3)
    next_state = sg(next_state)
    next_gamma_actions = sg(
        heads.gamma_actions(params["policy"], k_next, next_state, features, cfg)
    )
    next_q = sg(heads.gamma_values(params["value"], next_state, next_gamma_actions, cfg))
    pred_loss, pred_info, intrinsic, new_stats = heads.meanflow_loss(
        params["prediction"], stats, k_pred, state, action, next_state, cfg
    )
    reward = reward + intrinsic[:, None]
    gammas = jnp.asarray(heads.gamma_list(cfg["gamma"], cfg["multi_gammas"]), dtype=jnp.float32)
    target = sg(reward + (1 - done) * gammas[None] * next_q)
    critic_loss, critic_info, td_error = heads.critic_loss(
        params["value"], state, action, target, weights, cfg
    )
    actor_loss, actor_info = heads.actor_loss(
        params["policy"], params["value"], k_actor, state, features, cfg
    )
    info = {f"losses/{k}": v for k, v in {**critic_info, **actor_info, **pred_info}.items()}
    loss = cfg["critic_loss_weight"] * critic_loss + actor_loss + pred_loss
    return loss, info, td_error, new_stats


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
        assert not vla.load_in_4bit
        assert vla.fresh_window_steps == 0, vla.fresh_window_steps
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
            vla.max_step_tokens,
            vla.max_prompt_tokens,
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
        prediction, self.stats = heads.init_meanflow(k_pred, state_dim, action_dim, cfg)
        self.params = {
            "encoder": init_encoder(k_enc, self.hidden_size, tokens_num, cfg),
            "policy": heads.init_policy(k_policy, state_dim, action_dim, cfg),
            "value": heads.init_value(k_value, state_dim, action_dim, cfg),
            "prediction": prediction,
        }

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

        self._infer = jax.jit(self._infer_impl)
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

    def _infer_impl(self, params, key, image, action, reward, scalar_obs, warmup):
        cfg = self.cfg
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
        candidate_values = heads.value_forward(params["value"], candidates_state, candidates, cfg)
        best = jnp.argmax(candidate_values[:, -1])
        act, values = candidates[best], candidate_values[best]
        random_action = jax.random.uniform(k_random, act.shape) * 2.0 - 1.0
        return jnp.where(warmup, random_action, act), values, state[0]

    def infer(
        self,
        image: jax.Array,
        action: np.ndarray,
        reward: np.ndarray,
        scalar_obs: np.ndarray,
        warmup: bool,
    ) -> tuple[np.ndarray, dict, jax.Array]:
        """最新のステップの表現と前の行動・報酬（正規化したもの）・スカラーの観測から、行動 (A,)、価値の
        記録、ヘッドが読んだ状態。"""
        self.key, key = jax.random.split(self.key)
        action, values, state = self._infer(
            self.params,
            key,
            image,
            jnp.asarray(action, dtype=jnp.float32),
            jnp.asarray(reward, dtype=jnp.float32),
            jnp.asarray(scalar_obs, dtype=jnp.float32),
            jnp.asarray(warmup),
        )
        action, values = jax.device_get((action, values))
        report = {"value": float(values.mean())}
        gammas = heads.gamma_list(self.cfg["gamma"], self.cfg["multi_gammas"])
        if len(gammas) > 1:
            report.update(
                {f"value_g{g:.4f}": float(v) for g, v in zip(gammas, values, strict=True)}
            )
        return action, report, state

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
            head_grads, head_norm = nn.clip_by_global_norm(grads["params"], max_grad_norm)
            info["losses/head_grad_norm"] = head_norm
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
        """PyTorch のネットワークと同じ呼び方にするためのもの。JAX 版は学習と評価で計算が変わらない。"""
