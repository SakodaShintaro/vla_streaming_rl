# SPDX-License-Identifier: MIT
"""凍結した Qwen3.5 の JAX 版（ビジョンタワーと、言語モデルのストリーミングの順伝播）。

transformers の Qwen3_5ForConditionalGeneration を bf16 で読んだときと同じ計算をする（RMSNorm は fp32 で
計算して bf16 に戻す、GDN の再帰の中核は fp32、残差の流れは bf16）。言語モデルの部品は gdn_rtrl
（main_ws/exp2/qwen_rtrl.py、vl/stream.py）の実装を bf16 用に書き直したもの。

ストリーミングの形:
- 1 ステップ分のトークン（指示の文があればそれも含む文と画像）を、詰め物で 64 の倍数の長さにして 1 回の jit した関数で読む。
  詰め物のトークンは GDN の状態を変えず（減衰 0、beta 0）、KV にも書かない。
- full attention の層の KV は、トークンを順に書くリングで持ち、最も古いトークンから上書きする。どのスロットが
  生きているかはホストが ``key_valid`` で渡す。
- M-RoPE の角度は位置が大きくなっても狂わないよう、ホストで fp64 で計算して mod 2π を取る
  （fp32 で計算すると、位置が 10^6 を超えるあたりから速い周波数の角度がずれる）。
"""

import dataclasses
import glob
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
from huggingface_hub import snapshot_download
from safetensors import safe_open

# chunked delta rule のチャンクの長さ。1 回に読むトークンの数はこの倍数にする
CHUNK = 64
RMS_EPS = 1e-6
VISION_LN_EPS = 1e-6


def is_gdn(layer: int) -> bool:
    """Qwen3.5 の層の並び。GDN の層が 3 つ続いた後に full attention の層が 1 つ。"""
    return layer % 4 != 3


def load_config(model_id: str) -> dict:
    path = snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"])
    with open(f"{path}/config.json") as f:
        return json.load(f)


def load_preprocessor_config(model_id: str) -> dict:
    path = snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"])
    with open(f"{path}/preprocessor_config.json") as f:
        return json.load(f)


def load_weights(model_id: str, num_text_layers: int) -> dict:
    """ビジョンタワーと言語モデルの 0 .. num_text_layers - 1 層の凍結した重み。行列はチェックポイントの
    bf16 のまま、ノルムや減衰などの小さいベクトルは fp32 で持つ。"""
    path = snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"])
    files = sorted(glob.glob(f"{path}/*.safetensors"))
    assert len(files) == 1, files
    out = {"vision": {"blocks": []}, "text": {"layers": []}}
    with safe_open(files[0], "flax") as s:

        def raw(key: str) -> jax.Array:
            return s.get_tensor(key)

        def f32(key: str) -> jax.Array:
            return jnp.asarray(s.get_tensor(key), dtype=jnp.float32)

        v = "model.visual."
        vision = out["vision"]
        # Conv3d (768, 3, 2, 16, 16) は、パッチを平らにしたもの (3 * 2 * 16 * 16) への線形写像と同じ
        patch = raw(v + "patch_embed.proj.weight")
        vision["patch_w"] = patch.reshape(patch.shape[0], -1)
        vision["patch_b"] = raw(v + "patch_embed.proj.bias")
        vision["pos_embed"] = raw(v + "pos_embed.weight")
        names = set(s.keys())
        i = 0
        while f"{v}blocks.{i}.norm1.weight" in names:
            p = f"{v}blocks.{i}."
            vision["blocks"].append(
                {
                    "ln1_w": raw(p + "norm1.weight"),
                    "ln1_b": raw(p + "norm1.bias"),
                    "ln2_w": raw(p + "norm2.weight"),
                    "ln2_b": raw(p + "norm2.bias"),
                    "qkv_w": raw(p + "attn.qkv.weight"),
                    "qkv_b": raw(p + "attn.qkv.bias"),
                    "proj_w": raw(p + "attn.proj.weight"),
                    "proj_b": raw(p + "attn.proj.bias"),
                    "fc1_w": raw(p + "mlp.linear_fc1.weight"),
                    "fc1_b": raw(p + "mlp.linear_fc1.bias"),
                    "fc2_w": raw(p + "mlp.linear_fc2.weight"),
                    "fc2_b": raw(p + "mlp.linear_fc2.bias"),
                }
            )
            i += 1
        vision["merger"] = {
            "ln_w": raw(v + "merger.norm.weight"),
            "ln_b": raw(v + "merger.norm.bias"),
            "fc1_w": raw(v + "merger.linear_fc1.weight"),
            "fc1_b": raw(v + "merger.linear_fc1.bias"),
            "fc2_w": raw(v + "merger.linear_fc2.weight"),
            "fc2_b": raw(v + "merger.linear_fc2.bias"),
        }

        t = "model.language_model."
        text = out["text"]
        text["embed"] = raw(t + "embed_tokens.weight")
        for layer in range(num_text_layers):
            p = f"{t}layers.{layer}."
            d = {
                "ln_in": f32(p + "input_layernorm.weight"),
                "ln_post": f32(p + "post_attention_layernorm.weight"),
                "gate": raw(p + "mlp.gate_proj.weight"),
                "up": raw(p + "mlp.up_proj.weight"),
                "down": raw(p + "mlp.down_proj.weight"),
            }
            if is_gdn(layer):
                d["qkv"] = raw(p + "linear_attn.in_proj_qkv.weight")
                d["z"] = raw(p + "linear_attn.in_proj_z.weight")
                d["a"] = raw(p + "linear_attn.in_proj_a.weight")
                d["b"] = raw(p + "linear_attn.in_proj_b.weight")
                d["out"] = raw(p + "linear_attn.out_proj.weight")
                # (C, 1, CS) の depthwise 畳み込み。最後の列が今のトークンに掛かる
                d["conv"] = raw(p + "linear_attn.conv1d.weight")[:, 0]
                d["A_log"] = f32(p + "linear_attn.A_log")
                d["dt_bias"] = f32(p + "linear_attn.dt_bias")
                d["onorm"] = raw(p + "linear_attn.norm.weight")
            else:
                d["q"] = raw(p + "self_attn.q_proj.weight")
                d["k"] = raw(p + "self_attn.k_proj.weight")
                d["v"] = raw(p + "self_attn.v_proj.weight")
                d["o"] = raw(p + "self_attn.o_proj.weight")
                d["qn"] = f32(p + "self_attn.q_norm.weight")
                d["kn"] = f32(p + "self_attn.k_norm.weight")
            text["layers"].append(d)
    return out


# ---------------------------------------------------------------- 共通の部品


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class LoraWeight:
    """凍結した行列 ``base`` (out, in) に、LoRA の差分 scale * B A を足した重み。``mm`` に渡せる。"""

    base: jax.Array
    A: jax.Array
    B: jax.Array
    scale: jax.Array

    @property
    def shape(self) -> tuple[int, ...]:
        return self.base.shape


def mm(x: jax.Array, w: jax.Array | LoraWeight) -> jax.Array:
    """x @ w^T（nn.Linear と同じ向きの重み）。fp32 で積算して入力の dtype で返す。"""
    if isinstance(w, LoraWeight):
        delta = (x.astype(jnp.float32) @ w.A.T) @ w.B.T
        y = jnp.matmul(x, w.base.T, preferred_element_type=jnp.float32) + w.scale * delta
        return y.astype(x.dtype)
    return jnp.matmul(x, w.T, preferred_element_type=jnp.float32).astype(x.dtype)


def linear(x: jax.Array, w: jax.Array, b: jax.Array) -> jax.Array:
    """x @ w^T + b。cuBLAS と同じく fp32 でバイアスまで足してから 1 回だけ丸める。"""
    y = jnp.matmul(x, w.T, preferred_element_type=jnp.float32) + b.astype(jnp.float32)
    return y.astype(x.dtype)


def f32_apply(fn, x: jax.Array) -> jax.Array:
    """要素ごとの関数を fp32 で計算して入力の dtype に戻す（PyTorch の bf16 の要素ごとの演算と同じ）。"""
    return fn(x.astype(jnp.float32)).astype(x.dtype)


def zc_rms(x: jax.Array, w: jax.Array) -> jax.Array:
    """Qwen3.5 の 0 を中心にした RMSNorm。fp32 で計算して入力の dtype に戻す。"""
    xf = x.astype(jnp.float32)
    out = xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + RMS_EPS) * (1.0 + w)
    return out.astype(x.dtype)


def layer_norm(x: jax.Array, w: jax.Array, b: jax.Array, eps: float) -> jax.Array:
    """nn.LayerNorm。fp32 で計算して入力の dtype に戻す。"""
    xf = x.astype(jnp.float32)
    mean = xf.mean(-1, keepdims=True)
    var = ((xf - mean) ** 2).mean(-1, keepdims=True)
    out = (xf - mean) * jax.lax.rsqrt(var + eps) * w.astype(jnp.float32) + b.astype(jnp.float32)
    return out.astype(x.dtype)


def l2norm(x: jax.Array) -> jax.Array:
    return x * jax.lax.rsqrt(jnp.sum(x * x, -1, keepdims=True) + 1e-6)


def rotate_half(x: jax.Array) -> jax.Array:
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], -1)


def chunk_gdr(q, k, v, g, beta, S0):
    """chunked gated delta rule（transformers の torch_chunk_gated_delta_rule、チャンク 64）。fp32 で、
    q, k [L, H, DK]（q は l2 正規化して DK^-0.5 を掛けたもの、k は l2 正規化したもの）、v [L, H, DV]、
    g, beta [L, H]、S0 [H, DK, DV] -> 出力 [L, H, DV] と最後の状態。L は 64 の倍数。
    gdn_rtrl の main_ws/exp2/qwen_rtrl.py の chunk_gdr と同じ。"""
    L, H, DV, C = q.shape[0], q.shape[1], v.shape[2], CHUNK
    assert L % C == 0, L
    n = L // C

    def tr(x):  # [L, H, ...] -> [H, n, C, ...]
        return jnp.moveaxis(x, 0, 1).reshape(H, n, C, *x.shape[2:])

    q, k, v, g, beta = tr(q), tr(k), tr(v), tr(g), tr(beta)
    beta_e = beta[..., None]
    kb, vb = k * beta_e, v * beta_e
    cum = jnp.cumsum(g, -1)  # [H, n, C]
    upper = jnp.triu(jnp.ones((C, C), dtype=bool), 1)
    pair = jnp.exp(jnp.where(upper, -jnp.inf, cum[..., :, None] - cum[..., None, :]))
    ut = (kb @ jnp.swapaxes(k, -1, -2)) * pair
    intra = (q @ jnp.swapaxes(k, -1, -2)) * pair

    def solve(b):
        return jax.lax.linalg.triangular_solve(
            ut, b, left_side=True, lower=True, unit_diagonal=True
        )

    decay = jnp.exp(cum)[..., None]
    decay_rest = jnp.exp(cum[..., -1:] - cum)[..., None]
    nv = solve(vb)
    kc = solve(kb * decay)
    qd = q * decay
    kd = k * decay_rest
    cd = jnp.exp(cum[..., -1])[..., None, None]

    def body(S, i):
        v_new = nv[:, i] - kc[:, i] @ S
        o = qd[:, i] @ S + intra[:, i] @ v_new
        S = S * cd[:, i] + jnp.swapaxes(kd[:, i], -1, -2) @ v_new
        return S, o

    S, o = jax.lax.scan(body, S0, jnp.arange(n))  # o [n, H, C, DV]
    return jnp.moveaxis(o, 0, 1).reshape(H, L, DV).swapaxes(0, 1), S


# ---------------------------------------------------------------- ビジョンタワー


def vision_tables(grid_hw: list[tuple[int, int]], vision_config: dict) -> dict:
    """画像ごとのパッチの格子 (h, w) から、位置の埋め込みの補間の添字と重み、2 次元の RoPE の
    cos/sin、画像ごとに閉じた注意のマスクを作る（画像の大きさで決まる定数）。transformers の
    get_vision_interpolation_indices_and_weights（bilinear、align_corners）と
    get_vision_position_ids と同じ値になる。パッチは 2x2 の統合のブロックごとの順に並ぶ。"""
    merge = vision_config["spatial_merge_size"]
    side = int(vision_config["num_position_embeddings"] ** 0.5)
    head_dim = vision_config["hidden_size"] // vision_config["num_heads"]
    rows, cols, image_ids = [], [], []
    for index, (h, w) in enumerate(grid_hw):
        within = np.arange(h * w)
        in_col = within % merge
        in_row = (within // merge) % merge
        block_col = (within // (merge * merge)) % (w // merge)
        block_row = within // (merge * merge * (w // merge))
        rows.append((block_row * merge + in_row, h))
        cols.append((block_col * merge + in_col, w))
        image_ids.append(np.full(h * w, index))

    def taps(coord: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
        # align_corners=True の bilinear: 出力の位置 i を入力の (side - 1) * i / (size - 1) に写す
        pos = coord * (side - 1) / max(size - 1, 1)
        lo = np.clip(np.floor(pos).astype(np.int64), 0, side - 1)
        hi = np.clip(lo + 1, 0, side - 1)
        frac = pos - lo
        return np.stack([lo, hi], 1), np.stack([1.0 - frac, frac], 1)

    h_taps, h_weights = zip(*[taps(r, size) for r, size in rows])
    w_taps, w_weights = zip(*[taps(c, size) for c, size in cols])
    h_taps, h_weights = np.concatenate(h_taps), np.concatenate(h_weights)
    w_taps, w_weights = np.concatenate(w_taps), np.concatenate(w_weights)
    indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
    weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)
    # 2 次元の RoPE: 縦と横の位置に同じ周波数を使い、[縦, 横] を並べたものを 2 回並べる
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim // 2, 2) / (head_dim // 2)))
    row_pos = np.concatenate([r for r, _ in rows])
    col_pos = np.concatenate([c for c, _ in cols])
    freqs = np.concatenate([row_pos[:, None] * inv_freq, col_pos[:, None] * inv_freq], 1)
    freqs = np.concatenate([freqs, freqs], 1).astype(np.float32)
    image_ids = np.concatenate(image_ids)
    return {
        "interp_indices": jnp.asarray(indices, dtype=jnp.int32),
        "interp_weights": jnp.asarray(weights, dtype=jnp.float32),
        "cos": jnp.asarray(np.cos(freqs)),
        "sin": jnp.asarray(np.sin(freqs)),
        "mask": jnp.asarray(image_ids[:, None] == image_ids[None, :]),
    }


def smart_resize(
    height: int, width: int, factor: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """Qwen2VLImageProcessor の smart_resize と同じ。辺を factor の倍数にし、画素数を
    [min_pixels, max_pixels] に収める。"""
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def resize_matrix(in_size: int, out_size: int) -> np.ndarray:
    """torchvision の resize（bicubic、antialias=True）の 1 軸分の重み (out_size, in_size)。PyTorch の
    _upsample_bicubic2d_aa と同じ係数（PIL と同じ a = -0.5 の 3 次の核を、縮小なら幅を広げて使い、
    端で切って和が 1 になるように割る）。"""
    a = -0.5

    def cubic(x: float) -> float:
        x = abs(x)
        if x < 1.0:
            return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        elif x < 2.0:
            return (((x - 5.0) * x + 8.0) * x - 4.0) * a
        else:
            return 0.0

    scale = in_size / out_size
    support = 2.0 * scale if scale >= 1.0 else 2.0
    invscale = 1.0 / scale if scale >= 1.0 else 1.0
    matrix = np.zeros((out_size, in_size), dtype=np.float64)
    for i in range(out_size):
        center = scale * (i + 0.5)
        xmin = max(int(center - support + 0.5), 0)
        xmax = min(int(center + support + 0.5), in_size)
        weights = np.array(
            [cubic((j + xmin - center + 0.5) * invscale) for j in range(xmax - xmin)]
        )
        matrix[i, xmin:xmax] = weights / weights.sum()
    return matrix.astype(np.float32)


def patchify(
    images: jax.Array, resize_h: jax.Array, resize_w: jax.Array, vision_config: dict
) -> jax.Array:
    """[0, 1] の画像 (n, 3, H, W) を、Qwen2VLImageProcessor と同じく smart_resize の大きさに変えて
    （``resize_h`` (H', H)、``resize_w`` (W', W) の行列）、同じ並びのパッチ
    (n * gh * gw, 3 * temporal * patch * patch) にする。正規化は (x - 0.5) / 0.5、1 枚の画像を
    時間方向に temporal 枚並べる。"""
    x = jnp.einsum("ha,ncab,wb->nchw", resize_h, images.astype(jnp.float32), resize_w)
    n, c, H, W = x.shape
    p, merge, tp = (
        vision_config["patch_size"],
        vision_config["spatial_merge_size"],
        vision_config["temporal_patch_size"],
    )
    gh, gw = H // p, W // p
    x = (x - 0.5) / 0.5
    x = jnp.broadcast_to(x[:, None], (n, tp, c, H, W))
    x = x.reshape(n, tp, c, gh // merge, merge, p, gw // merge, merge, p)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return x.reshape(n * gh * gw, c * tp * p * p)


def vision_forward(vw: dict, tables: dict, patches: jax.Array, num_heads: int) -> jax.Array:
    """パッチ (N, 3 * 2 * 16 * 16) -> 統合した画像のトークン (N / 4, out_hidden) (bf16)。"""
    x = linear(patches.astype(jnp.bfloat16), vw["patch_w"], vw["patch_b"])
    pos = (vw["pos_embed"][tables["interp_indices"]] * tables["interp_weights"][..., None]).sum(1)
    x = x + pos.astype(jnp.bfloat16)
    N, D = x.shape
    hd = D // num_heads
    cos, sin = tables["cos"][:, None], tables["sin"][:, None]

    def block(x, b):
        h = layer_norm(x, b["ln1_w"], b["ln1_b"], VISION_LN_EPS)
        qkv = linear(h, b["qkv_w"], b["qkv_b"]).reshape(N, 3, num_heads, hd)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        qf, kf = q.astype(jnp.float32), k.astype(jnp.float32)
        q = (qf * cos + rotate_half(qf) * sin).astype(jnp.bfloat16)
        k = (kf * cos + rotate_half(kf) * sin).astype(jnp.bfloat16)
        s = jnp.einsum("qhd,khd->hqk", q, k, preferred_element_type=jnp.float32) * hd**-0.5
        s = jnp.where(tables["mask"][None], s, -jnp.inf)
        p = jax.nn.softmax(s, -1).astype(jnp.bfloat16)
        o = jnp.einsum("hqk,khd->qhd", p, v).reshape(N, D)
        x = x + linear(o, b["proj_w"], b["proj_b"])
        h = layer_norm(x, b["ln2_w"], b["ln2_b"], VISION_LN_EPS)
        h = f32_apply(lambda t: jax.nn.gelu(t, approximate=True), linear(h, b["fc1_w"], b["fc1_b"]))
        return x + linear(h, b["fc2_w"], b["fc2_b"])

    for b in vw["blocks"]:
        x = block(x, b)
    m = vw["merger"]
    x = layer_norm(x, m["ln_w"], m["ln_b"], VISION_LN_EPS).reshape(N // 4, 4 * D)
    x = f32_apply(lambda t: jax.nn.gelu(t, approximate=False), linear(x, m["fc1_w"], m["fc1_b"]))
    return linear(x, m["fc2_w"], m["fc2_b"])


# ---------------------------------------------------------------- 言語モデルのストリーミング


def text_rope_tables(positions: np.ndarray, text_config: dict) -> tuple[np.ndarray, np.ndarray]:
    """M-RoPE の位置 (L, 3)（時間・縦・横の整数）から、cos, sin (L, rotary_dim)。角度は fp64 で
    計算して 2π で mod を取る（ExactPhaseRotaryEmbedding と同じ）。周波数ごとに時間・縦・横の
    どれを使うかは interleaved M-RoPE の並べ方。"""
    rope = text_config["rope_parameters"]
    head_dim = text_config["head_dim"]
    rot = int(head_dim * rope["partial_rotary_factor"])
    inv_freq = 1.0 / (
        rope["rope_theta"] ** (np.arange(0, rot, 2, dtype=np.float32) / rot).astype(np.float64)
    )
    # torch は inv_freq を fp32 で作るので、同じ値にそろえる
    inv_freq = inv_freq.astype(np.float32).astype(np.float64)
    section = rope["mrope_section"]
    axis = np.zeros(rot // 2, dtype=np.int64)
    for dim, offset in enumerate((1, 2), start=1):
        axis[offset : section[dim] * 3 : 3] = dim
    phases = positions[:, axis].astype(np.float64) * inv_freq
    freqs = np.remainder(phases, 2.0 * math.pi).astype(np.float32)
    freqs = np.concatenate([freqs, freqs], -1)
    return np.cos(freqs), np.sin(freqs)


def init_stream_state(tw: dict, num_layers: int, text_config: dict, capacity: int) -> dict:
    """流れの空の状態。GDN の層は再帰の状態 S (fp32) と畳み込みが読む直前のトークンの射影、
    full attention の層は KV のスロット ``capacity`` 個（RoPE を掛けた後のキーを持つ）。"""
    state = {}
    for layer in range(num_layers):
        d = tw["layers"][layer]
        if is_gdn(layer):
            H = d["A_log"].shape[0]
            DV = d["onorm"].shape[0]
            DK = (d["qkv"].shape[0] - H * DV) // (2 * H)
            CS = d["conv"].shape[1]
            state[f"S{layer}"] = jnp.zeros((H, DK, DV), jnp.float32)
            state[f"c{layer}"] = jnp.zeros((CS - 1, d["qkv"].shape[0]), jnp.bfloat16)
        else:
            nkv = text_config["num_key_value_heads"]
            hd = text_config["head_dim"]
            state[f"k{layer}"] = jnp.zeros((capacity, nkv, hd), jnp.bfloat16)
            state[f"v{layer}"] = jnp.zeros((capacity, nkv, hd), jnp.bfloat16)
    return state


def gdn_layer(d: dict, state: dict, layer: int, x: jax.Array, valid: jax.Array, length):
    """GDN の層 1 つで、詰め物つきのトークン列 x (L, D) を前の状態から読む。"""
    L = x.shape[0]
    H = d["A_log"].shape[0]
    DV = d["onorm"].shape[0]
    DK = (d["qkv"].shape[0] - H * DV) // (2 * H)
    CS = d["conv"].shape[1]
    h = zc_rms(x, d["ln_in"])
    pre = mm(h, d["qkv"])
    full = jnp.concatenate([state[f"c{layer}"], pre])  # (CS - 1 + L, C)
    # 次のステップの畳み込みが読む、最後の CS - 1 個の本物のトークンの射影
    new_conv = jax.lax.dynamic_slice_in_dim(full, length, CS - 1)
    conv = sum(full[w : w + L].astype(jnp.float32) * d["conv"][:, w] for w in range(CS))
    qkv = jax.nn.silu(conv).astype(jnp.bfloat16).astype(jnp.float32)
    q = l2norm(qkv[:, : H * DK].reshape(L, H, DK)) * DK**-0.5
    k = l2norm(qkv[:, H * DK : 2 * H * DK].reshape(L, H, DK))
    v = qkv[:, 2 * H * DK :].reshape(L, H, DV)
    beta = f32_apply(jax.nn.sigmoid, mm(h, d["b"])).astype(jnp.float32)
    g = -jnp.exp(d["A_log"]) * jax.nn.softplus(mm(h, d["a"]).astype(jnp.float32) + d["dt_bias"])
    valid_e = valid[:, None]
    beta = jnp.where(valid_e, beta, 0.0)
    g = jnp.where(valid_e, g, 0.0)
    o, S = chunk_gdr(q, k, v, g, beta, state[f"S{layer}"])
    # RMSNormGated: fp32 で正規化して bf16 に戻し、重みを掛けてから fp32 で SiLU のゲート
    o = o.astype(jnp.bfloat16).astype(jnp.float32)
    o = (o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + RMS_EPS)).astype(jnp.bfloat16)
    z = mm(h, d["z"]).reshape(L, H, DV).astype(jnp.float32)
    o = ((d["onorm"] * o).astype(jnp.float32) * jax.nn.silu(z)).astype(jnp.bfloat16)
    x = x + mm(o.reshape(L, H * DV), d["out"])
    return x, {f"S{layer}": S, f"c{layer}": new_conv}


def attention_layer(
    d: dict,
    state: dict,
    layer: int,
    x: jax.Array,
    valid: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    write_index: jax.Array,
    key_valid: jax.Array,
    text_config: dict,
):
    """full attention の層 1 つ。クエリは KV のスロットのうち ``key_valid`` のものと、このステップの
    自分以前の本物のトークンを読む。このステップの本物のトークンの KV は ``write_index`` の
    スロットに書く（詰め物は書かない）。"""
    L = x.shape[0]
    nq, nkv, hd = (
        text_config["num_attention_heads"],
        text_config["num_key_value_heads"],
        text_config["head_dim"],
    )
    rot = cos.shape[-1]
    h = zc_rms(x, d["ln_in"])
    qg = mm(h, d["q"]).reshape(L, nq, 2 * hd)
    q, gate = qg[..., :hd], qg[..., hd:].reshape(L, nq * hd)
    q = zc_rms(q, d["qn"])
    k = zc_rms(mm(h, d["k"]).reshape(L, nkv, hd), d["kn"])
    v = mm(h, d["v"]).reshape(L, nkv, hd)
    cos_e, sin_e = cos[:, None], sin[:, None]

    def rope(t):
        tr = t[..., :rot]
        return jnp.concatenate([tr * cos_e + rotate_half(tr) * sin_e, t[..., rot:]], -1)

    q, k = rope(q), rope(k)
    rep = nq // nkv
    cache_k = jnp.repeat(state[f"k{layer}"], rep, axis=1)
    cache_v = jnp.repeat(state[f"v{layer}"], rep, axis=1)
    cur_k, cur_v = jnp.repeat(k, rep, axis=1), jnp.repeat(v, rep, axis=1)
    scale = hd**-0.5
    s_cache = jnp.einsum("qhd,khd->hqk", q, cache_k, preferred_element_type=jnp.float32) * scale
    s_cur = jnp.einsum("qhd,khd->hqk", q, cur_k, preferred_element_type=jnp.float32) * scale
    s_cache = jnp.where(key_valid[None, None], s_cache, -jnp.inf)
    causal = jnp.tril(jnp.ones((L, L), dtype=bool)) & valid[None, :]
    s_cur = jnp.where(causal[None], s_cur, -jnp.inf)
    p = jax.nn.softmax(jnp.concatenate([s_cache, s_cur], -1), -1).astype(jnp.bfloat16)
    capacity = cache_k.shape[0]
    o = jnp.einsum("hqk,khd->qhd", p[..., :capacity], cache_v) + jnp.einsum(
        "hqk,khd->qhd", p[..., capacity:], cur_v
    )
    o = o.reshape(L, nq * hd)
    o = (o.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))).astype(jnp.bfloat16)
    x = x + mm(o, d["o"])
    new = {
        f"k{layer}": state[f"k{layer}"].at[write_index].set(k, mode="drop"),
        f"v{layer}": state[f"v{layer}"].at[write_index].set(v, mode="drop"),
    }
    return x, new


def mlp(d: dict, x: jax.Array) -> jax.Array:
    m = zc_rms(x, d["ln_post"])
    act = f32_apply(jax.nn.silu, mm(m, d["gate"]))
    return x + mm(act * mm(m, d["up"]), d["down"])


def text_forward(
    tw: dict,
    state: dict,
    ids: jax.Array,
    image_index: jax.Array,
    image_tokens: jax.Array,
    valid: jax.Array,
    length,
    cos: jax.Array,
    sin: jax.Array,
    write_index: jax.Array,
    key_valid: jax.Array,
    num_layers: int,
    text_config: dict,
) -> tuple[list[jax.Array], dict]:
    """詰め物つきのトークン列 ids (L,) を、層 0 .. num_layers - 1 で前の状態から読む。``image_index``
    の位置の埋め込みは画像のトークン ``image_tokens`` に置き換える。hidden_states（層 i の入力、
    最後は層 num_layers - 1 の出力）の並びと、新しい状態を返す。"""
    x = tw["embed"][ids]
    x = x.at[image_index].set(image_tokens.astype(x.dtype))
    hidden = [x]
    new_state = dict(state)
    for layer in range(num_layers):
        d = tw["layers"][layer]
        if is_gdn(layer):
            x, updates = gdn_layer(d, state, layer, x, valid, length)
        else:
            x, updates = attention_layer(
                d, state, layer, x, valid, cos, sin, write_index, key_valid, text_config
            )
        x = mlp(d, x)
        new_state.update(updates)
        hidden.append(x)
    return hidden, new_state


# ---------------------------------------------------------------- 言語モデルの区間の読み直し（学習用）


# 区間の attention で、1 回に読むクエリのトークンの数。区間の長さはこの倍数にする
QUERY_CHUNK = 256


def segment_attention_layer(
    d: dict,
    cache_k: jax.Array,
    cache_v: jax.Array,
    x: jax.Array,
    segment: dict,
    text_config: dict,
) -> jax.Array:
    """full attention の層 1 つで、複数のティックのトークン x (L, D) をまとめて読む。``attention_layer`` で
    1 ティックずつ読むのと同じ計算で、区間の中のキーと値にも勾配が流れる。

    KV のスロットは区間の始めのもの。各クエリは、自分以前のトークンのうち、流れの中の通し番号が
    ``first_visible`` 以上のもの（自分のティックの直前までの窓と、自分のティック）を読む。クエリを
    ``QUERY_CHUNK`` 個ずつに分け、注意の重みは逆伝播で計算し直してメモリを抑える。"""
    L = x.shape[0]
    assert L % QUERY_CHUNK == 0, L
    nq, nkv, hd = (
        text_config["num_attention_heads"],
        text_config["num_key_value_heads"],
        text_config["head_dim"],
    )
    rot = segment["cos"].shape[-1]
    h = zc_rms(x, d["ln_in"])
    qg = mm(h, d["q"]).reshape(L, nq, 2 * hd)
    q, gate = zc_rms(qg[..., :hd], d["qn"]), qg[..., hd:].reshape(L, nq * hd)
    k = zc_rms(mm(h, d["k"]).reshape(L, nkv, hd), d["kn"])
    v = mm(h, d["v"]).reshape(L, nkv, hd)
    cos, sin = segment["cos"][:, None], segment["sin"][:, None]

    def rope(t):
        tr = t[..., :rot]
        return jnp.concatenate([tr * cos + rotate_half(tr) * sin, t[..., rot:]], -1)

    # ヘッドは、同じキーと値を読む nq / nkv 個ずつの組に分ける
    q, k = rope(q).reshape(L, nkv, nq // nkv, hd), rope(k)
    capacity = cache_k.shape[0]

    @jax.checkpoint
    def read(q, k, v, start):
        def take(t):
            return jax.lax.dynamic_slice_in_dim(t, start, QUERY_CHUNK)

        chunk, first = take(q), take(segment["first_visible"])[:, None]

        def scores(keys, visible):
            s = jnp.einsum("qnrd,knd->nrqk", chunk, keys, preferred_element_type=jnp.float32)
            return jnp.where(visible, s * hd**-0.5, -jnp.inf)

        cache_visible = (segment["cache_index"] >= 0) & (segment["cache_index"] >= first)
        order = jnp.arange(L)
        visible = (order <= take(order)[:, None]) & (segment["token_index"] >= first)
        # 詰め物のクエリはどのトークンも読まないと NaN になるので、自分だけは必ず読む
        visible |= order == take(order)[:, None]
        s = jnp.concatenate([scores(cache_k, cache_visible), scores(k, visible)], -1)
        p = jax.nn.softmax(s, -1).astype(jnp.bfloat16)
        return jnp.einsum("nrqk,knd->qnrd", p[..., :capacity], cache_v) + jnp.einsum(
            "nrqk,knd->qnrd", p[..., capacity:], v
        )

    o = jax.lax.map(lambda start: read(q, k, v, start), jnp.arange(0, L, QUERY_CHUNK))
    o = o.reshape(L, nq * hd)
    o = (o.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))).astype(jnp.bfloat16)
    return x + mm(o, d["o"])


def segment_forward(
    embed: jax.Array, layers: list[dict], state: dict, segment: dict, text_config: dict
) -> jax.Array:
    """複数のティックのトークンを、区間の始めの状態 ``state`` からまとめて読み、最後の層の出力の
    画像のトークンの行 (画像のトークンの数, D) を fp32 で返す。重みと区間の中のトークンには勾配が流れ、
    ``state`` より前には流れない。層ごとに、逆伝播で計算し直す。

    ``segment`` の ids, cos, sin, valid, token_index, first_visible は (L, ...) で、詰め物は後ろに置く。
    image_index, image_tokens は画像のトークンの位置と埋め込み。cache_index は KV のスロットごとの、
    書かれているトークンの通し番号（空なら -1）。"""
    x = embed[segment["ids"]]
    x = x.at[segment["image_index"]].set(segment["image_tokens"].astype(x.dtype))
    for index, d in enumerate(layers):

        @jax.checkpoint
        def layer(d, x, index=index):
            if is_gdn(index):
                x, _ = gdn_layer(d, state, index, x, segment["valid"], segment["length"])
            else:
                x = segment_attention_layer(
                    d, state[f"k{index}"], state[f"v{index}"], x, segment, text_config
                )
            return mlp(d, x)

        x = layer(d, x)
    return x[segment["image_index"]].astype(jnp.float32)
