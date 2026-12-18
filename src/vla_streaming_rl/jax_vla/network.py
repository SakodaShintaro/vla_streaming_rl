# SPDX-License-Identifier: MIT
"""画像と指示の文から行動を出す VLA のネットワーク。

凍結した VLM（``StreamEncoder``）が観測を読んで画像のトークンの表現を作り、学習する射影とトークンを混ぜる
層が状態にして、方策・行動価値・予測のヘッドが読む。学習（リプレイの窓と、``streaming_update`` なら最新の
窓）、推論、LoRA 付きの層の読みは、それぞれ 1 つの jit した関数にしてある。

``use_lora`` なら、ヘッドが読む層の手前の ``num_lora_layers`` 層（GDN と full attention）に LoRA を付け、
``lora_vision`` ならビジョンタワーにも付ける（lora_qwen.py を参照）。``streaming_update`` の LoRA の勾配は、
前のティックの読みについて取る。前のティックの LoRA 付きの層の入力・状態・感度と、そのときの LoRA の重み
（1 回前の更新の重み）を残しておき、学習の中で層を読み直して勾配を取る。値は前のティックで読んだものと
同じになる。
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import DictConfig

from vla_streaming_rl.jax_vla import heads, lora_gdn, lora_qwen, nn, qwen
from vla_streaming_rl.jax_vla.encoder import StreamEncoder
from vla_streaming_rl.jax_vla.taesd import TAESD
from vla_streaming_rl.scalar_obs import STATE_SCALAR_INDICES

sg = jax.lax.stop_gradient

POLICY_KINDS = ("meanflow", "tanh")
VALUE_KINDS = ("mlp", "hyperspherical")
PREDICTION_KINDS = ("meanflow", "latent_td", "video")
# 状態のパラメータの分け方。actor の最適化器が持つものと、critic（価値ヘッド）の最適化器が持つもの
ACTOR_KEYS = ("encoder", "policy", "prediction")
CRITIC_KEYS = ("value",)
# 勾配をまとめてクリップする組。方策ヘッドの勾配は残り（エンコーダ・価値ヘッド・予測ヘッド）とは別に
# クリップする。方策ヘッドの補助の損失の勾配が大きくても、critic の勾配まで縮めないように
HEAD_CLIP_KEYS = ("encoder", "value", "prediction")


def policy_config(policy: DictConfig) -> dict:
    kind = policy.kind
    assert kind in POLICY_KINDS, kind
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
    kind = value.kind
    assert kind in VALUE_KINDS, kind
    assert value.num_bins >= 1, value.num_bins
    cfg = {
        "value_kind": kind,
        "value_hidden_dim": value.hidden_dim,
        "value_block_num": value.block_num,
        "num_bins": value.num_bins,
        "value_detach_state": bool(value.detach_state),
    }
    if kind == "mlp":
        cfg["value_sparsity"] = float(value.sparsity)
    elif kind == "hyperspherical":
        pass
    else:
        assert False, kind
    return cfg


def prediction_config(prediction: DictConfig, token_dim: int) -> dict:
    kind = prediction.kind
    assert kind in PREDICTION_KINDS, kind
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
    elif kind == "video":
        assert prediction.token_dim == token_dim, (prediction.token_dim, token_dim)
        assert prediction.patch >= 1, prediction.patch
        assert prediction.sample_steps >= 1, prediction.sample_steps
        cfg.update(
            {
                "video_vae_model_id": prediction.vae_model_id,
                "video_patch": prediction.patch,
                "video_sample_steps": prediction.sample_steps,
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
    prediction_state: jax.Array,
    next_state: jax.Array,
    video: jax.Array,
    action: jax.Array,
    reward: jax.Array,
    done: jax.Array,
    weights: jax.Array,
    cfg: dict,
):
    """現在の状態（勾配あり）と次の状態、窓の画像の VAE の潜在 (B, 2, ...)（予測ヘッドが video でなければ
    幅 0）、遷移の行動、報酬と終端 (B, 1)、重要度の重み (B,) からヘッドの損失。損失、記録、TD 誤差 (B,)、
    進めたヘッドの状態を返す。``prediction_state`` は予測ヘッドが読む現在の状態（値は ``state`` と同じ）。"""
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
        prediction_state,
        action,
        next_state,
        next_gamma_actions[:, -1],
        video,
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


class JaxVLANetwork:
    """パラメータ・最適化器の状態・ヘッドの統計と、jit した学習・推論・表現の関数を持つ。

    ``represent`` は観測を流れに積んで画像のトークンの表現 (num_positions, hidden_size) を返す
    （``use_lora`` なら LoRA 付きの層の出力で、層の状態と感度を 1 ティック進める）。"""

    def __init__(
        self,
        *,
        image_shapes: list[tuple[int, ...]],
        action_dim: int,
        args: DictConfig,
        seed: int,
    ) -> None:
        vla = args.vla
        self.cfg = head_config(args, action_dim)
        cfg = self.cfg
        self.use_lora = vla.use_lora
        lora_start = vla.image_layer_start - vla.num_lora_layers if self.use_lora else None
        self.lora_vision = self.use_lora and vla.lora_vision
        if self.use_lora:
            assert vla.image_layer_stop == vla.image_layer_start + 1
            assert 1 <= vla.num_lora_layers <= vla.image_layer_start, vla.num_lora_layers
            # ビジョンタワーの出力は言語モデルの最初の層に入るので、言語モデルの層もすべて LoRA 付きにする
            assert not self.lora_vision or lora_start == 0, (vla.lora_vision, lora_start)
        self.encoder = StreamEncoder(
            vla.model_id,
            [tuple(shape) for shape in image_shapes],
            vla.image_layer_start,
            vla.image_layer_stop,
            lora_start,
            self.lora_vision,
            vla.stream_window_tokens,
        )
        # 動画予測の目標を作る凍結した VAE（予測ヘッドが video のときだけ）
        self.video_vae: TAESD | None = None
        if cfg["prediction_kind"] == "video":
            self.video_vae = TAESD(
                cfg["video_vae_model_id"], [tuple(shape) for shape in image_shapes]
            )
            cfg["video_latent_shape"] = self.video_vae.latent_shape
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

        # LoRA 付きの層の元の重み（凍結）、GDN の層の凍結した A、学習する LoRA。層の種類（"gdn" か
        # "attention"）は jit の外の定数
        self.lora_scale = vla.lora_alpha / vla.lora_rank
        self.lora_rank = vla.lora_rank
        self.lora_kinds: tuple[str, ...] = ()
        self.lora: dict = {"text": [], "vision": {}}
        self.const = {"bases": [], "frozen": []}
        if self.use_lora:
            layers = self.encoder.weights["text"]["layers"]
            k_text, k_vision = jax.random.split(k_lora)
            kinds = []
            for index, key in zip(
                range(lora_start, vla.image_layer_start),
                jax.random.split(k_text, vla.num_lora_layers),
                strict=True,
            ):
                if qwen.is_gdn(index):
                    base = lora_gdn.load_base(layers[index])
                    lora, frozen = lora_gdn.init_lora(key, base, vla.lora_rank)
                    kinds.append("gdn")
                else:
                    base = lora_qwen.load_attention_base(layers[index])
                    lora, frozen = lora_qwen.init_attention_lora(key, base, vla.lora_rank), {}
                    kinds.append("attention")
                self.const["bases"].append(base)
                self.const["frozen"].append(frozen)
                self.lora["text"].append(lora)
            self.lora_kinds = tuple(kinds)
            if self.lora_vision:
                self.const["vision"] = self.encoder.weights["vision"]
                self.lora["vision"] = lora_qwen.init_vision_lora(
                    k_vision, self.encoder.weights["vision"], vla.lora_rank
                )
            self._reset_lora()
        # 前のティックの LoRA 付きの層の読み（streaming の勾配を取り直すのに使う）
        self.previous_inputs: dict | None = None
        self.latest_inputs: dict | None = None

        self._infer = jax.jit(lambda *inputs: self._infer_impl(cfg, *inputs))
        self._predict_video = jax.jit(self._predict_video_impl)
        self._lora_represent = jax.jit(self._lora_represent_impl)
        # 感度の更新は層の読みとは別の jit にする。同じ jit にすると一時領域が 7GiB を超える（Animal-AI の
        # 1 ティックで、別なら層の読みが 0.5GiB、全層の感度の更新が 0.8GiB）
        self._advance_traces = jax.jit(self._advance_traces_impl)

    # ------------------------------------------------------------ 表現

    def representation_shape(self) -> tuple[int, int]:
        return (self.num_positions, self.hidden_size)

    def video_latent_shape(self) -> tuple[int, ...]:
        """リプレイバッファに積む画像の VAE の潜在の形。VAE を使わないなら幅 0。"""
        if self.video_vae is None:
            return (0,)
        return self.video_vae.latent_shape

    def encode_video(self, images: list[np.ndarray]) -> jax.Array:
        """観測の画像 (3, H, W) の並びの VAE の潜在 (n, C, h, w)。VAE を使わないなら幅 0 の配列。"""
        if self.video_vae is None:
            return jnp.zeros((0,))
        return self.video_vae.encode(np.stack(images))

    def _predict_video_impl(self, params, prediction_stats, decoder_weights, key, state, action):
        latent = heads.video_generate(
            params["prediction"], prediction_stats, key, state[None], action[None], self.cfg
        )
        return self.video_vae.decode_fn(decoder_weights, latent[0])

    def predict_video(self, state: jax.Array, action: np.ndarray) -> np.ndarray:
        """ヘッドが読んだ状態 (state_dim,) と選んだ行動（[-1, 1] に正規化したもの）(A,) から予測した、次の
        ステップの観測の画像 (n, 3, H, W)（[0, 1]）。予測ヘッドが video のときだけ使える。"""
        assert self.video_vae is not None
        self.key, key = jax.random.split(self.key)
        images = self._predict_video(
            self.params,
            self.stats["prediction"],
            self.video_vae.decoder_weights,
            key,
            state,
            jnp.asarray(action, dtype=jnp.float32),
        )
        return np.asarray(images)

    def _reset_lora(self) -> None:
        """LoRA 付きの層の状態（GDN の層の再帰の状態、full attention の層の KV）と感度を空にする。"""
        self.lora_states = []
        self.traces = []
        for kind, base in zip(self.lora_kinds, self.const["bases"], strict=True):
            if kind == "gdn":
                self.lora_states.append(lora_gdn.init_state(base))
                self.traces.append(lora_gdn.init_trace(base, self.lora_rank))
            elif kind == "attention":
                self.lora_states.append(lora_qwen.init_attention_state(base, self.encoder.capacity))
                self.traces.append({})
            else:
                assert False, kind

    def lora_image(self, const: dict, lora: dict, inputs: dict) -> tuple[jax.Array, list, list]:
        """LoRA 付きの層（``lora_vision`` ならビジョンタワーも）を、残した入力・状態・感度から読み直した
        画像のトークンの出力 (P, hidden) と、層ごとの次の状態と感度を進める量。"""
        x = inputs["x"]
        if self.lora_vision:
            image_tokens = lora_qwen.vision_forward(
                const["vision"],
                lora["vision"],
                self.lora_scale,
                self.encoder.vision_tables,
                inputs["patches"],
                self.encoder.vision_config["num_heads"],
            )
            x = x.at[inputs["image_positions"]].set(image_tokens.astype(x.dtype))
        y, next_states, auxes = lora_qwen.stack_forward(
            self.lora_kinds,
            const["bases"],
            const["frozen"],
            lora["text"],
            self.lora_scale,
            x,
            inputs["valid"],
            inputs["length"],
            inputs["states"],
            inputs["traces"],
            inputs["stream"],
        )
        return y[inputs["image_positions"]], next_states, auxes

    def _lora_represent_impl(self, const, lora, inputs):
        return self.lora_image(const, lora, inputs)

    def _advance_traces_impl(self, const: dict, auxes: list[dict], inputs: dict) -> list[dict]:
        """GDN の層の感度をこのステップの分だけ進める。full attention の層は感度を持たない（空のまま）。"""
        new_traces = []
        for kind, base, frozen, trace, aux, state in zip(
            self.lora_kinds,
            const["bases"],
            const["frozen"],
            inputs["traces"],
            auxes,
            inputs["states"],
            strict=True,
        ):
            if kind == "gdn":
                new_traces.append(
                    lora_gdn.advance_trace(
                        base, frozen, self.lora_scale, trace, aux, state[0], inputs["valid"]
                    )
                )
            elif kind == "attention":
                new_traces.append({})
            else:
                assert False, kind
        return new_traces

    def represent(
        self,
        images: list[np.ndarray],
        scalar_obs: np.ndarray,
        prev_action: np.ndarray,
        reward: float,
        instruction: str,
        reset_state: bool,
    ) -> jax.Array:
        out, image_positions, length, stream, patches = self.encoder.represent(
            images, scalar_obs, prev_action, reward, instruction, reset_state
        )
        if not self.use_lora:
            return out
        if reset_state:
            self._reset_lora()
        inputs = {
            "x": out,
            "valid": jnp.arange(out.shape[0]) < length,
            "length": jnp.asarray(length, dtype=jnp.int32),
            "states": self.lora_states,
            "traces": self.traces,
            "image_positions": jnp.asarray(image_positions, dtype=jnp.int32),
            "stream": stream,
            "patches": patches,
        }
        image, self.lora_states, auxes = self._lora_represent(self.const, self.lora, inputs)
        self.traces = self._advance_traces(self.const, auxes, inputs)
        # このティックの読みに使った LoRA の重み。次のティックの学習の勾配はこの重みで取る
        inputs["lora"] = self.lora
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
        """jit した学習の 1 回の更新と、更新せずにバッチの TD 誤差 (B,) だけを返す関数。
        学習の更新は、``streaming`` が None ならリプレイの窓だけで学ぶ。"""
        cfg = self.cfg
        frequencies = self.frequencies
        features = self.gamma_features
        lora_image = self.lora_image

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
            prediction_state = state
            video = batch["video"]
            action = batch["actions"][:, 1]
            reward = batch["rewards"][:, 1]
            done = batch["dones"][:, 1]
            weights = batch["weights"]
            if streaming is not None:
                # 前のティックの表現を LoRA まで勾配が届くように読み直し、最新の窓を 1 サンプル足す。
                # 自分の状態の潜在を予測するヘッドの損失の勾配は LoRA に流さない（予測しやすい表現に寄って
                # 状態の尺度が膨らむ）。video は目標が凍結した VAE の潜在で動かないので、LoRA まで流す
                image = lora_image(const, train["lora"], streaming["inputs"])[0]
                stream_obs = jnp.stack([image, streaming["next_obs"].astype(jnp.float32)])[None]
                stream_state, stream_next_state = window_states(
                    enc,
                    stream_obs,
                    streaming["actions"][None],
                    streaming["rewards"][None],
                    streaming["scalar_obs"][None],
                )
                state = jnp.concatenate([state, stream_state])
                if cfg["prediction_kind"] == "video":
                    stream_prediction_state = stream_state
                else:
                    stream_prediction_state = sg(stream_state)
                prediction_state = jnp.concatenate([prediction_state, stream_prediction_state])
                next_state = jnp.concatenate([next_state, stream_next_state])
                video = jnp.concatenate([video, streaming["video"][None]])
                action = jnp.concatenate([action, streaming["actions"][None, 1]])
                reward = jnp.concatenate([reward, streaming["rewards"][None, 1]])
                done = jnp.concatenate([done, streaming["dones"][None, 1]])
                weights = jnp.concatenate([weights, jnp.ones(1)])
            loss, info, td_error, new_stats = head_terms(
                params,
                stats,
                key,
                features,
                state,
                prediction_state,
                next_state,
                video,
                action,
                reward,
                done,
                weights,
                cfg,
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

        def td_error(params, stats, key, batch, const):
            return loss_fn({"params": params}, stats, key, batch, None, const)[1][1]

        # パラメータと最適化器の状態と統計はその場で書き換える。LoRA は前のティックの読みが同じ配列を
        # 持っていることがあるので donate しない
        return jax.jit(learn, donate_argnums=(0, 2, 3)), jax.jit(td_error)

    def parameter_count(self) -> int:
        return sum(x.size for x in jax.tree.leaves((self.params, self.lora)))

    def eval(self) -> None:
        """評価モードにする。推論で、価値ヘッドの入力の正規化の統計を進めなくなる。"""
        cfg = {**self.cfg, "training": False}
        self._infer = jax.jit(lambda *inputs: self._infer_impl(cfg, *inputs))
