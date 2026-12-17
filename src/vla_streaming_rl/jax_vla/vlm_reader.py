# SPDX-License-Identifier: MIT
"""凍結した VLM で観測を読む部分と、その表現をヘッドが読む状態にする関数。どのエージェントのネットワークも共有する。

``VLMReader`` は ``StreamEncoder`` と、``use_lora_gdn`` なら LoRA 付きの GDN の層を持つ。LoRA の勾配は前の
ティックの読みについて取るので、前のティックの LoRA 付きの層の入力・状態・感度と、そのときの LoRA の重み
（1 回前の更新の重み）を残しておく。学習の中で ``lora_image`` で層を読み直すと、値は前のティックで読んだ
ものと同じになる。
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig

from vla_streaming_rl.jax_vla import heads, lora_gdn, nn, qwen
from vla_streaming_rl.jax_vla.encoder import StreamEncoder
from vla_streaming_rl.scalar_obs import STATE_SCALAR_INDICES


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


class VLMReader:
    """観測を流れに積んで画像のトークンの表現を返す。ヘッドのパラメータと学習は、継承するネットワークが持つ。

    ``represent`` は画像のトークンの表現 (num_positions, hidden_size) を返す（``use_lora_gdn`` なら LoRA 付きの
    GDN の層の出力で、再帰の状態と感度を 1 ティック進める）。"""

    def __init__(
        self,
        *,
        image_shapes: list[tuple[int, ...]],
        action_dim: int,
        args: DictConfig,
        lora_key: jax.Array,
    ) -> None:
        vla = args.vla
        self.use_lora_gdn = vla.use_lora_gdn
        lora_start = vla.image_layer_start - vla.num_lora_gdn_layers if self.use_lora_gdn else None
        if self.use_lora_gdn:
            assert vla.image_layer_stop == vla.image_layer_start + 1
            assert vla.num_lora_gdn_layers >= 1, vla.num_lora_gdn_layers
        self.encoder = StreamEncoder(
            vla.model_id,
            [tuple(shape) for shape in image_shapes],
            vla.image_layer_start,
            vla.image_layer_stop,
            lora_start,
            vla.stream_window_tokens,
        )
        self.num_positions = self.encoder.num_positions
        self.hidden_size = self.encoder.hidden_size
        self.tokens_num = self.num_positions + action_dim + 1 + len(STATE_SCALAR_INDICES)
        self.state_dim = self.tokens_num * vla.token_dim
        self.frequencies = jnp.asarray(
            scalar_frequencies(vla.token_dim, vla.scalar_min_period, vla.scalar_max_period)
        )
        self.gamma_features = jnp.asarray(
            heads.gamma_features(float(args.gamma), [float(g) for g in args.multi_gammas])
        )

        # LoRA 付きの GDN の層の元の重み（凍結）、凍結した A、学習する LoRA
        self.lora_scale = vla.gdn_lora_alpha / vla.gdn_lora_rank
        self.lora: list[dict] = []
        self.const = {"bases": [], "frozen": []}
        if self.use_lora_gdn:
            layers = self.encoder.weights["text"]["layers"]
            for index, key in zip(
                range(lora_start, vla.image_layer_start),
                jax.random.split(lora_key, vla.num_lora_gdn_layers),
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
