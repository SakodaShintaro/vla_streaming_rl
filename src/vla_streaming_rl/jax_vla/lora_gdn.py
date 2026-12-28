# SPDX-License-Identifier: MIT
"""LoRA 付きの GDN の層の JAX 版。

scripts/jax_vla_reference/lora_gdn.py の ``LoRAGDNLayer`` の ``streaming`` の計算と同じ。1 ステップ分の
トークンは詰め物で長さを 64 の倍数にそろえ、詰め物のトークンは状態を変えない（log alpha 0、beta 0）。
バッチは 1 で、トークンの軸を先頭に持つ。LoRA の勾配は 1 ステップの中だけを通り、前のステップから
持ち越した状態で切る。

パラメータは層ごとに ``{"A": {target: (rank, in)}, "B": {target: (out, rank)}}``。再帰に入る射影
（k, v, a, b）の A は学習せず、``frozen`` に置く。
"""

import jax
import jax.numpy as jnp
import numpy as np

from vla_streaming_rl.jax_vla import qwen

LORA_TARGETS = ("q", "k", "v", "z", "a", "b", "out", "gate", "up", "down")
RECURRENT_TARGETS = ("k", "v", "a", "b")


def load_base(tw_layer: dict) -> dict:
    """qwen.load_weights の GDN の層の重みを、層の計算に使う fp32 の元の重みにする。"""
    H = tw_layer["A_log"].shape[0]
    DV = tw_layer["onorm"].shape[0]
    DK = (tw_layer["qkv"].shape[0] - H * DV) // (2 * H)
    qkv = tw_layer["qkv"].astype(jnp.float32)
    return {
        "input_norm": tw_layer["ln_in"],
        "q": qkv[: H * DK],
        "k": qkv[H * DK : 2 * H * DK],
        "v": qkv[2 * H * DK :],
        "conv": tw_layer["conv"].astype(jnp.float32),
        "z": tw_layer["z"].astype(jnp.float32),
        "a": tw_layer["a"].astype(jnp.float32),
        "b": tw_layer["b"].astype(jnp.float32),
        "A_log": tw_layer["A_log"],
        "dt_bias": tw_layer["dt_bias"],
        "out_norm": tw_layer["onorm"].astype(jnp.float32),
        "out": tw_layer["out"].astype(jnp.float32),
        "post_norm": tw_layer["ln_post"],
        "gate": tw_layer["gate"].astype(jnp.float32),
        "up": tw_layer["up"].astype(jnp.float32),
        "down": tw_layer["down"].astype(jnp.float32),
    }


def dims(base: dict) -> tuple[int, int, int, int, int]:
    """(ヘッド数, d_k, d_v, 畳み込みの幅, 隠れの幅)。"""
    H = base["A_log"].shape[0]
    return (
        H,
        base["k"].shape[0] // H,
        base["out_norm"].shape[0],
        base["conv"].shape[1],
        base["q"].shape[1],
    )


def init_lora(key: jax.Array, base: dict, rank: int) -> tuple[dict, dict]:
    """LoRA の初期値（学習するもの）と、再帰に入る射影の凍結した A。A は一様乱数
    U(-1/sqrt(in), 1/sqrt(in))、B は 0 で始め、学習の始めは凍結した層と同じ。"""
    params = {"A": {}, "B": {}}
    frozen = {}
    keys = jax.random.split(key, len(LORA_TARGETS))
    for target, k in zip(LORA_TARGETS, keys, strict=True):
        out_features, in_features = base[target].shape
        bound = in_features**-0.5
        A = jax.random.uniform(k, (rank, in_features), jnp.float32, -bound, bound)
        if target in RECURRENT_TARGETS:
            frozen[target] = A
        else:
            params["A"][target] = A
        params["B"][target] = jnp.zeros((out_features, rank), jnp.float32)
    return params, frozen


def init_state(base: dict) -> tuple[jax.Array, jax.Array]:
    """再帰状態 S (H, d_k, d_v) と、畳み込みが読む直前の CS - 1 トークンの正規化した入力。"""
    H, dk, dv, cs, D = dims(base)
    return jnp.zeros((H, dk, dv), jnp.float32), jnp.zeros((cs - 1, D), jnp.float32)


def lora_A(params: dict, frozen: dict, target: str) -> jax.Array:
    return frozen[target] if target in RECURRENT_TARGETS else params["A"][target]


def proj(
    params: dict, frozen: dict, scale: float, target: str, weight: jax.Array, x: jax.Array
) -> jax.Array:
    """凍結した線形写像に LoRA の差分を足したもの。"""
    return x @ weight.T + scale * (x @ lora_A(params, frozen, target).T) @ params["B"][target].T


def zc_rms(x: jax.Array, w: jax.Array) -> jax.Array:
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + qwen.RMS_EPS) * (1.0 + w)


def forward(
    base: dict,
    frozen: dict,
    params: dict,
    scale: float,
    x: jax.Array,
    valid: jax.Array,
    length: jax.Array,
    S_prev: jax.Array,
    h_prev: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """1 ステップ分のトークンの層の入力 x (L, D)（詰め物は ``valid`` が偽で、後ろに詰めてある）を、
    前の状態 S_prev と h_prev から読む。学習するのは LoRA だけで、前の状態の勾配は切る。
    層の出力 (L, D) と、次の S と h を返す。"""
    L = x.shape[0]
    H, dk, dv, cs, D = dims(base)
    sg = jax.lax.stop_gradient
    h = zc_rms(x, base["input_norm"])
    h_all = jnp.concatenate([sg(h_prev), h])  # (cs - 1 + L, D)
    qkv_pre = jnp.concatenate(
        [proj(params, frozen, scale, t, base[t], h_all) for t in ("q", "k", "v")], -1
    )
    conv = sum(qkv_pre[w : w + L] * base["conv"][:, w] for w in range(cs))  # SiLU の前
    act = jax.nn.silu(conv)
    q = qwen.l2norm(act[:, : H * dk].reshape(L, H, dk)) * dk**-0.5
    k = qwen.l2norm(act[:, H * dk : 2 * H * dk].reshape(L, H, dk))
    v = act[:, 2 * H * dk :].reshape(L, H, dv)
    beta = jax.nn.sigmoid(proj(params, frozen, scale, "b", base["b"], h))
    a_pre = proj(params, frozen, scale, "a", base["a"], h) + base["dt_bias"]
    log_alpha = -jnp.exp(base["A_log"]) * jax.nn.softplus(a_pre)
    valid_e = valid[:, None]
    log_alpha = jnp.where(valid_e, log_alpha, 0.0)
    beta = jnp.where(valid_e, beta, 0.0)
    o, S_next = qwen.chunk_gdr(q, k, v, log_alpha, beta, sg(S_prev))
    z = proj(params, frozen, scale, "z", base["z"], h).reshape(L, H, dv)
    o = o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + qwen.RMS_EPS) * base["out_norm"]
    o = o * jax.nn.silu(z)
    y = x + proj(params, frozen, scale, "out", base["out"], o.reshape(L, H * dv))
    post = zc_rms(y, base["post_norm"])
    mlp = jax.nn.silu(proj(params, frozen, scale, "gate", base["gate"], post)) * proj(
        params, frozen, scale, "up", base["up"], post
    )
    y = y + proj(params, frozen, scale, "down", base["down"], mlp)
    h_next = jax.lax.dynamic_slice_in_dim(h_all, length, cs - 1)
    return y, sg(S_next), sg(h_next)


def stack_forward(
    bases: list[dict],
    frozens: list[dict],
    params: list[dict],
    scale: float,
    x: jax.Array,
    valid: jax.Array,
    length: jax.Array,
    states: list[tuple[jax.Array, jax.Array]],
) -> tuple[jax.Array, list]:
    """LoRA 付きの層を下から順に読む。最も上の層の出力 (L, D) と、層ごとの次の (S, h) を返す。"""
    next_states = []
    for base, frozen, p, (S, h) in zip(bases, frozens, params, states, strict=True):
        x, S_next, h_next = forward(base, frozen, p, scale, x, valid, length, S, h)
        next_states.append((S_next, h_next))
    return x, next_states


def numpy_tree(tree):
    """チェックポイントに書くために、配列を numpy にしたもの。"""
    return jax.tree.map(np.asarray, tree)
