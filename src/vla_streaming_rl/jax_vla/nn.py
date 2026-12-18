# SPDX-License-Identifier: MIT
"""ヘッドとエンコーダの学習する部分に使う、関数の形の部品。

パラメータは PyTorch と同じ向きで持つ（線形写像は ``{"w": (out, in), "b": (out,)}``）。初期化も PyTorch の
既定と同じ分布にする（``nn.Linear`` は重みもバイアスも U(-1/sqrt(in), 1/sqrt(in))、``nn.LayerNorm`` は 1 と 0）。
"""

import math

import jax
import jax.numpy as jnp
import numpy as np


def uniform(key: jax.Array, shape: tuple[int, ...], bound: float) -> jax.Array:
    return jax.random.uniform(key, shape, jnp.float32, -bound, bound)


def init_linear(key: jax.Array, in_features: int, out_features: int) -> dict:
    """``nn.Linear`` の既定の初期化。"""
    kw, kb = jax.random.split(key)
    bound = in_features**-0.5
    return {
        "w": uniform(kw, (out_features, in_features), bound),
        "b": uniform(kb, (out_features,), bound),
    }


def init_linear_no_bias(key: jax.Array, in_features: int, out_features: int) -> dict:
    return {"w": uniform(key, (out_features, in_features), in_features**-0.5)}


def init_xavier_linear(key: jax.Array, in_features: int, out_features: int) -> dict:
    """xavier_uniform の重みと 0 のバイアス。"""
    bound = math.sqrt(6.0 / (in_features + out_features))
    return {"w": uniform(key, (out_features, in_features), bound), "b": jnp.zeros(out_features)}


def init_zero_linear(in_features: int, out_features: int) -> dict:
    return {"w": jnp.zeros((out_features, in_features)), "b": jnp.zeros(out_features)}


def init_layer_norm(dim: int) -> dict:
    return {"w": jnp.ones(dim), "b": jnp.zeros(dim)}


def linear(p: dict, x: jax.Array) -> jax.Array:
    return x @ p["w"].T + p["b"]


def matmul(p: dict, x: jax.Array) -> jax.Array:
    """バイアスのない線形写像。"""
    return x @ p["w"].T


def layer_norm(x: jax.Array, eps: float) -> jax.Array:
    """重みのない LayerNorm。"""
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) * jax.lax.rsqrt(var + eps)


def affine_layer_norm(p: dict, x: jax.Array, eps: float) -> jax.Array:
    return layer_norm(x, eps) * p["w"] + p["b"]


def gelu(x: jax.Array) -> jax.Array:
    """``nn.GELU`` の既定（erf を使う厳密な形）。"""
    return jax.nn.gelu(x, approximate=False)


def attention(q: jax.Array, k: jax.Array, v: jax.Array, heads: int) -> jax.Array:
    """マスクのない多頭注意。q, k, v は (..., T, C) で、ヘッドに分けて読み、(..., T, C) に戻す。"""
    shape = q.shape
    head_dim = shape[-1] // heads

    def split(x):
        return x.reshape(*x.shape[:-1], heads, head_dim)

    scores = jnp.einsum("...qhd,...khd->...hqk", split(q), split(k)) * head_dim**-0.5
    out = jnp.einsum("...hqk,...khd->...qhd", jax.nn.softmax(scores, -1), split(v))
    return out.reshape(shape)


# ---------------------------------------------------------------- SimbaBlock


def init_simba(key: jax.Array, channels: int, init_fn) -> dict:
    """``SimbaBlock``。``init_fn`` は線形写像の初期化（価値ヘッドは xavier にする）。"""
    k1, k2 = jax.random.split(key)
    return {"fc1": init_fn(k1, channels, channels), "fc2": init_fn(k2, channels, channels)}


def simba(p: dict, x: jax.Array) -> jax.Array:
    return x + linear(p["fc2"], jax.nn.relu(linear(p["fc1"], layer_norm(x, 1e-5))))


# ---------------------------------------------------------------- SpatialTransformerBlock


def init_spatial_block(key: jax.Array, dim: int, layer_scale_init: float) -> dict:
    """``SpatialTransformerBlock``（q, k に全体の幅の LayerNorm を掛ける、バイアスのない注意と MLP）。"""
    keys = jax.random.split(key, 6)
    return {
        "ln1": init_layer_norm(dim),
        "ln2": init_layer_norm(dim),
        "query": init_linear_no_bias(keys[0], dim, dim),
        "key": init_linear_no_bias(keys[1], dim, dim),
        "value": init_linear_no_bias(keys[2], dim, dim),
        "proj": init_linear_no_bias(keys[3], dim, dim),
        "q_norm": init_layer_norm(dim),
        "k_norm": init_layer_norm(dim),
        "fc1": init_linear_no_bias(keys[4], dim, 4 * dim),
        "fc2": init_linear_no_bias(keys[5], 4 * dim, dim),
        "attn_gamma": jnp.full(dim, layer_scale_init),
        "mlp_gamma": jnp.full(dim, layer_scale_init),
    }


def spatial_block(p: dict, x: jax.Array, heads: int) -> jax.Array:
    h = affine_layer_norm(p["ln1"], x, 1e-5)
    q = affine_layer_norm(p["q_norm"], matmul(p["query"], h), 1e-5)
    k = affine_layer_norm(p["k_norm"], matmul(p["key"], h), 1e-5)
    y = matmul(p["proj"], attention(q, k, matmul(p["value"], h), heads))
    x = x + p["attn_gamma"] * y
    h = affine_layer_norm(p["ln2"], x, 1e-5)
    return x + p["mlp_gamma"] * matmul(p["fc2"], gelu(matmul(p["fc1"], h)))


# ---------------------------------------------------------------- timm の Block


def init_timm_block(key: jax.Array, dim: int) -> dict:
    """timm の ``Block``（qkv はバイアスなし、ほかはバイアスあり、MLP は 4 倍、LayerNorm の eps は 1e-6）。"""
    keys = jax.random.split(key, 4)
    return {
        "norm1": init_layer_norm(dim),
        "qkv": init_linear_no_bias(keys[0], dim, 3 * dim),
        "proj": init_linear(keys[1], dim, dim),
        "norm2": init_layer_norm(dim),
        "fc1": init_linear(keys[2], dim, 4 * dim),
        "fc2": init_linear(keys[3], 4 * dim, dim),
    }


def timm_block(p: dict, x: jax.Array, heads: int) -> jax.Array:
    h = affine_layer_norm(p["norm1"], x, 1e-6)
    q, k, v = jnp.split(matmul(p["qkv"], h), 3, axis=-1)
    x = x + linear(p["proj"], attention(q, k, v, heads))
    h = affine_layer_norm(p["norm2"], x, 1e-6)
    return x + linear(p["fc2"], gelu(linear(p["fc1"], h)))


# ---------------------------------------------------------------- 埋め込み


def fourier_embeds(embed_dim: int, coords: jax.Array) -> jax.Array:
    """``get_fourier_embeds_from_coordinates`` と同じ sin/cos の特徴。(..., n) -> (..., n, embed_dim)。"""
    half = embed_dim // 2
    freqs = jnp.exp(jnp.arange(half, dtype=jnp.float32) * -(math.log(10000.0) / (half - 1)))
    angles = coords[..., None] * freqs
    return jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], -1)


def fourier_embeds_np(embed_dim: int, coords: np.ndarray) -> np.ndarray:
    """``fourier_embeds`` の numpy 版（定数の表を作るのに使う）。"""
    half = embed_dim // 2
    freqs = np.exp(np.arange(half, dtype=np.float32) * -np.float32(math.log(10000.0) / (half - 1)))
    angles = coords[..., None].astype(np.float32) * freqs
    return np.concatenate([np.sin(angles), np.cos(angles)], -1)


# ---------------------------------------------------------------- 最適化


def init_streaming_optimizer(params) -> dict:
    """``streaming_update`` の状態（パラメータと同じ形の、適格度トレースと増分の大きさの減衰つきの最大値）。"""
    return {
        "trace": jax.tree.map(jnp.zeros_like, params),
        "max": jax.tree.map(jnp.zeros_like, params),
    }


def streaming_update(
    params,
    grads,
    state: dict,
    delta: jax.Array,
    lr: float,
    trace_decay: float,
    retention: float,
    reset: jax.Array,
):
    """Stream-X の StreamingOptimizer の 1 回の更新。トレース z <- trace_decay * z + grads を進め、増分
    delta * z を、その絶対値の減衰つきの最大値 v <- max(retention * v, |delta * z|) で要素ごとに割って
    lr 倍を足す。1 回の変位は要素ごとに lr 以下になる。``reset`` ならトレースを更新のあとで消す。"""
    eps = 1e-8
    trace = jax.tree.map(lambda z, g: trace_decay * z + g, state["trace"], grads)
    largest = jax.tree.map(
        lambda v, z: jnp.maximum(retention * v, jnp.abs(delta * z)), state["max"], trace
    )
    params = jax.tree.map(lambda w, z, v: w + lr * delta * z / (v + eps), params, trace, largest)
    trace = jax.tree.map(lambda z: jnp.where(reset, 0.0, z), trace)
    return params, {"trace": trace, "max": largest}


def global_norm(tree) -> jax.Array:
    return jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree.leaves(tree)))


def clip_by_global_norm(tree, max_norm: float):
    """``nn.utils.clip_grad_norm_`` と同じクリップ。クリップした勾配と、クリップ前のノルム。"""
    norm = global_norm(tree)
    scale = jnp.minimum(max_norm / (norm + 1e-6), 1.0)
    return jax.tree.map(lambda x: x * scale, tree), norm


# ---------------------------------------------------------------- 通算の平均と分散


def init_running_stats(shape: tuple[int, ...]) -> dict:
    return {"count": jnp.zeros(()), "mean": jnp.zeros(shape), "sum_squares": jnp.zeros(shape)}


def update_running_stats(stats: dict, x: jax.Array) -> dict:
    """座標ごとの通算の平均と、平均からの偏差の 2 乗和を 1 サンプル進める（Welford）。"""
    count = stats["count"] + 1
    mean = stats["mean"] + (x - stats["mean"]) / count
    sum_squares = stats["sum_squares"] + (x - stats["mean"]) * (x - mean)
    return {"count": count, "mean": mean, "sum_squares": sum_squares}


def normalize_by_running_stats(stats: dict, x: jax.Array) -> jax.Array:
    """座標ごとに平均を引いて標準偏差で割る。標本分散が取れない 1 サンプルまでは分散を 1 とする。"""
    variance = jnp.where(
        stats["count"] < 2, 1.0, stats["sum_squares"] / jnp.maximum(stats["count"] - 1, 1)
    )
    return (x - stats["mean"]) * jax.lax.rsqrt(variance + 1e-8)
