# SPDX-License-Identifier: MIT
"""Qwen3.5 の言語モデルの層（GDN と full attention）とビジョンタワーに LoRA を付けたものの JAX 版。

言語モデルは、ヘッドが読む層の手前の連続した層に LoRA を付ける。GDN の層は lora_gdn の層で、再帰の状態を
通る過去のステップへの勾配を RTRL の感度で運ぶ。full attention の層の過去のステップの KV は勾配を切り
（感度は運ばない）、このステップのトークンを通る勾配だけを取る。どちらの層も fp32 で計算する。

ビジョンタワーは、凍結したものと同じく bf16 で計算し、LoRA の差分だけ fp32 で足して 1 回だけ丸める。
B が 0 の初期値では凍結したものと同じ出力になる。

パラメータは層ごとに ``{"A": {target: (rank, in)}, "B": {target: (out, rank)}}``。
"""

import jax
import jax.numpy as jnp

from vla_streaming_rl.jax_vla import lora_gdn, qwen

ATTENTION_TARGETS = ("q", "k", "v", "o", "gate", "up", "down")
VISION_BLOCK_TARGETS = ("qkv", "proj", "fc1", "fc2")
VISION_MERGER_TARGETS = ("fc1", "fc2")


def init_targets(key: jax.Array, shapes: dict, rank: int) -> dict:
    """target ごとの (out, in) の形から LoRA の初期値。A は U(-1/sqrt(in), 1/sqrt(in))、B は 0。"""
    params = {"A": {}, "B": {}}
    for (target, (out_features, in_features)), k in zip(
        shapes.items(), jax.random.split(key, len(shapes)), strict=True
    ):
        bound = in_features**-0.5
        params["A"][target] = jax.random.uniform(k, (rank, in_features), jnp.float32, -bound, bound)
        params["B"][target] = jnp.zeros((out_features, rank), jnp.float32)
    return params


def delta(params: dict, scale: float, target: str, x: jax.Array) -> jax.Array:
    """LoRA の差分 s B A x（fp32）。"""
    x = x.astype(jnp.float32)
    return scale * (x @ params["A"][target].T) @ params["B"][target].T


# ---------------------------------------------------------------- full attention の層


def load_attention_base(tw_layer: dict) -> dict:
    """qwen.load_weights の full attention の層の重み。行列は bf16 のまま持ち、fp32 の入力と掛けるときに
    fp32 にする（bf16 から fp32 への変換は値を変えない）。"""
    return {
        "input_norm": tw_layer["ln_in"],
        "q": tw_layer["q"],
        "k": tw_layer["k"],
        "v": tw_layer["v"],
        "o": tw_layer["o"],
        "q_norm": tw_layer["qn"],
        "k_norm": tw_layer["kn"],
        "post_norm": tw_layer["ln_post"],
        "gate": tw_layer["gate"],
        "up": tw_layer["up"],
        "down": tw_layer["down"],
    }


def attention_dims(base: dict) -> tuple[int, int, int]:
    """(クエリのヘッド数, KV のヘッド数, ヘッドの幅)。"""
    hd = base["q_norm"].shape[0]
    return base["q"].shape[0] // (2 * hd), base["k"].shape[0] // hd, hd


def init_attention_lora(key: jax.Array, base: dict, rank: int) -> dict:
    return init_targets(key, {t: base[t].shape for t in ATTENTION_TARGETS}, rank)


def init_attention_state(base: dict, capacity: int) -> tuple[jax.Array, jax.Array]:
    """KV のスロット ``capacity`` 個（RoPE を掛けた後のキー）の 0。"""
    _, nkv, hd = attention_dims(base)
    return (
        jnp.zeros((capacity, nkv, hd), jnp.bfloat16),
        jnp.zeros((capacity, nkv, hd), jnp.bfloat16),
    )


def attention_proj(params: dict, scale: float, target: str, weight: jax.Array, x: jax.Array):
    return x @ weight.T + delta(params, scale, target, x)


def attention_forward(
    base: dict,
    params: dict,
    scale: float,
    x: jax.Array,
    valid: jax.Array,
    cache_k: jax.Array,
    cache_v: jax.Array,
    stream: dict,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """qwen.attention_layer と mlp を、LoRA を足して fp32 で計算したもの。``stream`` は RoPE の
    ``cos``、``sin`` (L, rotary)、KV を書くスロット ``write_index`` (L,)、生きているスロット
    ``key_valid`` (capacity,)。過去の KV は定数として読む。層の出力 (L, D) と書いた後の KV を返す。"""
    L = x.shape[0]
    nq, nkv, hd = attention_dims(base)
    rep = nq // nkv
    cos = stream["cos"].astype(jnp.float32)[:, None]
    sin = stream["sin"].astype(jnp.float32)[:, None]
    rot = cos.shape[-1]
    h = lora_gdn.zc_rms(x, base["input_norm"])
    qg = attention_proj(params, scale, "q", base["q"], h).reshape(L, nq, 2 * hd)
    q, gate = qg[..., :hd], qg[..., hd:].reshape(L, nq * hd)
    q = lora_gdn.zc_rms(q, base["q_norm"])
    k = lora_gdn.zc_rms(
        attention_proj(params, scale, "k", base["k"], h).reshape(L, nkv, hd), base["k_norm"]
    )
    v = attention_proj(params, scale, "v", base["v"], h).reshape(L, nkv, hd)

    def rope(t):
        tr = t[..., :rot]
        return jnp.concatenate([tr * cos + qwen.rotate_half(tr) * sin, t[..., rot:]], -1)

    q, k = rope(q), rope(k)
    # クエリのヘッド g * rep + r は KV のヘッド g を読む（qwen.attention_layer の repeat と同じ）
    qr = q.reshape(L, nkv, rep, hd) * hd**-0.5
    s_cache = jnp.einsum("qgrd,kgd->grqk", qr, jax.lax.stop_gradient(cache_k).astype(jnp.float32))
    s_cur = jnp.einsum("qgrd,kgd->grqk", qr, k)
    s_cache = jnp.where(stream["key_valid"][None, None, None], s_cache, -jnp.inf)
    causal = jnp.tril(jnp.ones((L, L), dtype=bool)) & valid[None, :]
    s_cur = jnp.where(causal[None, None], s_cur, -jnp.inf)
    p = jax.nn.softmax(jnp.concatenate([s_cache, s_cur], -1), -1)
    capacity = cache_k.shape[0]
    o = jnp.einsum(
        "grqk,kgd->qgrd", p[..., :capacity], jax.lax.stop_gradient(cache_v).astype(jnp.float32)
    ) + jnp.einsum("grqk,kgd->qgrd", p[..., capacity:], v)
    o = o.reshape(L, nq * hd) * jax.nn.sigmoid(gate)
    y = x + attention_proj(params, scale, "o", base["o"], o)
    post = lora_gdn.zc_rms(y, base["post_norm"])
    mlp = jax.nn.silu(attention_proj(params, scale, "gate", base["gate"], post)) * attention_proj(
        params, scale, "up", base["up"], post
    )
    y = y + attention_proj(params, scale, "down", base["down"], mlp)
    write_index = stream["write_index"]
    new_k = cache_k.at[write_index].set(k.astype(cache_k.dtype), mode="drop")
    new_v = cache_v.at[write_index].set(v.astype(cache_v.dtype), mode="drop")
    return y, jax.lax.stop_gradient(new_k), jax.lax.stop_gradient(new_v)


# ---------------------------------------------------------------- 言語モデルの層の並び

# 層ごとの順伝播。学習で勾配を取るときは、層ごとに活性を捨てて逆伝播で計算し直す
_gdn_forward = jax.checkpoint(lora_gdn.forward, static_argnums=(3,))
_attention_forward = jax.checkpoint(attention_forward, static_argnums=(2,))


def stack_forward(
    kinds: tuple[str, ...],
    bases: list[dict],
    frozens: list[dict],
    params: list[dict],
    scale: float,
    x: jax.Array,
    valid: jax.Array,
    length: jax.Array,
    states: list[tuple[jax.Array, jax.Array]],
    traces: list[dict],
    stream: dict,
) -> tuple[jax.Array, list, list]:
    """LoRA 付きの層を下から順に読む。``kinds`` は層ごとの "gdn" か "attention"、``states`` は GDN の層の
    (S, h) か full attention の層の (K, V)。最も上の層の出力 (L, D)、層ごとの次の状態、層ごとの感度を
    進める量（full attention の層は空）を返す。"""
    next_states, auxes = [], []
    for kind, base, frozen, p, state, trace in zip(
        kinds, bases, frozens, params, states, traces, strict=True
    ):
        if kind == "gdn":
            S, h = state
            x, S_next, h_next, aux = _gdn_forward(
                base, frozen, p, scale, x, valid, length, S, h, trace
            )
            next_states.append((S_next, h_next))
            auxes.append(aux)
        elif kind == "attention":
            cache_k, cache_v = state
            x, new_k, new_v = _attention_forward(base, p, scale, x, valid, cache_k, cache_v, stream)
            next_states.append((new_k, new_v))
            auxes.append({})
        else:
            assert False, kind
    return x, next_states, auxes


# ---------------------------------------------------------------- ビジョンタワー


def init_vision_lora(key: jax.Array, vw: dict, rank: int) -> dict:
    k_blocks, k_merger = jax.random.split(key)
    blocks = [
        init_targets(k, {t: b[f"{t}_w"].shape for t in VISION_BLOCK_TARGETS}, rank)
        for b, k in zip(vw["blocks"], jax.random.split(k_blocks, len(vw["blocks"])), strict=True)
    ]
    merger = init_targets(
        k_merger, {t: vw["merger"][f"{t}_w"].shape for t in VISION_MERGER_TARGETS}, rank
    )
    return {"blocks": blocks, "merger": merger}


def vision_linear(
    params: dict, scale: float, target: str, x: jax.Array, w: jax.Array, b: jax.Array
) -> jax.Array:
    """qwen.linear に LoRA の差分を足したもの。fp32 で足してから 1 回だけ丸める。"""
    y = jnp.matmul(x, w.T, preferred_element_type=jnp.float32) + b.astype(jnp.float32)
    return (y + delta(params, scale, target, x)).astype(x.dtype)


def vision_forward(
    vw: dict, lora: dict, scale: float, tables: dict, patches: jax.Array, num_heads: int
) -> jax.Array:
    """qwen.vision_forward に LoRA を足したもの。パッチ -> 統合した画像のトークン (N / 4, out_hidden)
    (bf16)。"""
    x = qwen.linear(patches.astype(jnp.bfloat16), vw["patch_w"], vw["patch_b"])
    pos = (vw["pos_embed"][tables["interp_indices"]] * tables["interp_weights"][..., None]).sum(1)
    x = x + pos.astype(jnp.bfloat16)
    N, D = x.shape
    hd = D // num_heads
    cos, sin = tables["cos"][:, None], tables["sin"][:, None]

    def block(x, b, p):
        h = qwen.layer_norm(x, b["ln1_w"], b["ln1_b"], qwen.VISION_LN_EPS)
        qkv = vision_linear(p, scale, "qkv", h, b["qkv_w"], b["qkv_b"]).reshape(N, 3, num_heads, hd)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        qf, kf = q.astype(jnp.float32), k.astype(jnp.float32)
        q = (qf * cos + qwen.rotate_half(qf) * sin).astype(jnp.bfloat16)
        k = (kf * cos + qwen.rotate_half(kf) * sin).astype(jnp.bfloat16)
        s = jnp.einsum("qhd,khd->hqk", q, k, preferred_element_type=jnp.float32) * hd**-0.5
        s = jnp.where(tables["mask"][None], s, -jnp.inf)
        attn = jax.nn.softmax(s, -1).astype(jnp.bfloat16)
        o = jnp.einsum("hqk,khd->qhd", attn, v).reshape(N, D)
        x = x + vision_linear(p, scale, "proj", o, b["proj_w"], b["proj_b"])
        h = qwen.layer_norm(x, b["ln2_w"], b["ln2_b"], qwen.VISION_LN_EPS)
        h = qwen.f32_apply(
            lambda t: jax.nn.gelu(t, approximate=True),
            vision_linear(p, scale, "fc1", h, b["fc1_w"], b["fc1_b"]),
        )
        return x + vision_linear(p, scale, "fc2", h, b["fc2_w"], b["fc2_b"])

    for b, p in zip(vw["blocks"], lora["blocks"], strict=True):
        x = jax.checkpoint(block)(x, b, p)
    m = vw["merger"]
    mp = lora["merger"]
    x = qwen.layer_norm(x, m["ln_w"], m["ln_b"], qwen.VISION_LN_EPS).reshape(N // 4, 4 * D)
    x = qwen.f32_apply(
        lambda t: jax.nn.gelu(t, approximate=False),
        vision_linear(mp, scale, "fc1", x, m["fc1_w"], m["fc1_b"]),
    )
    return vision_linear(mp, scale, "fc2", x, m["fc2_w"], m["fc2_b"])
