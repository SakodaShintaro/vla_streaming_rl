# SPDX-License-Identifier: MIT
"""LoRA 付きの GDN の層と、その LoRA の B に対する再帰状態の感度（RTRL）の JAX 版。

networks/modules/lora_gdn.py の ``LoRAGDNLayer`` の streaming（``use_trace``）の計算と同じ。1 ステップ分の
トークンは詰め物で長さを 64 の倍数にそろえ、詰め物のトークンは状態も感度も変えない（減衰 0、beta 0、
a の即時項も消す）。バッチは 1 で、トークンの軸を先頭に持つ。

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


def init_trace(base: dict, rank: int) -> dict:
    """B_k, B_v, B_a, B_b に対する S の感度 (H, d_k, d_v, rank) の 0。"""
    H, dk, dv, _, _ = dims(base)
    return {target: jnp.zeros((H, dk, dv, rank), jnp.float32) for target in RECURRENT_TARGETS}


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


def correction(params: dict, trace: dict) -> jax.Array:
    """値は 0 で、B に対する勾配が前の状態を通る分（運んだ感度との縮約）になる項 (H, d_k, d_v)。"""
    H, dk, dv, r = trace["v"].shape
    B = params["B"]
    c = (
        jnp.einsum("hijp,hjp->hij", trace["v"], B["v"].reshape(H, dv, r))
        + jnp.einsum("hijp,hp->hij", trace["a"], B["a"])
        + jnp.einsum("hijp,hp->hij", trace["b"], B["b"])
        + jnp.einsum("hijp,hip->hij", trace["k"], B["k"].reshape(H, dk, r))
    )
    return c - jax.lax.stop_gradient(c)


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
    trace: dict,
) -> tuple[jax.Array, jax.Array, jax.Array, dict]:
    """1 ステップ分のトークンの層の入力 x (L, D)（詰め物は ``valid`` が偽で、後ろに詰めてある）を、
    前の状態 S_prev と h_prev から読む。学習するのは LoRA だけで、前の状態と元の重みの勾配は切り、
    運んだ感度 ``trace`` との縮約で過去のステップを通る勾配を足す。層の出力 (L, D)、次の S と h、
    感度を進めるのに使う量を返す。"""
    L = x.shape[0]
    H, dk, dv, cs, D = dims(base)
    sg = jax.lax.stop_gradient
    S = sg(S_prev) + correction(params, trace)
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
    o, S_next = qwen.chunk_gdr(q, k, v, log_alpha, beta, S)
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
    aux = {
        "h_all": h_all,
        "conv": conv,
        "k": k,
        "v": v,
        "alpha": jnp.exp(log_alpha),
        "beta": beta,
        "a_pre": a_pre,
    }
    return y, sg(S_next), sg(h_next), jax.tree.map(sg, aux)


def silu_grad(c: jax.Array) -> jax.Array:
    s = jax.nn.sigmoid(c)
    return s * (1.0 + c * (1.0 - s))


def advance_trace(
    base: dict,
    frozen: dict,
    scale: float,
    trace: dict,
    aux: dict,
    S_start: jax.Array,
    valid: jax.Array,
) -> dict:
    """感度を、このステップのトークンの分だけ進める（``LoRAGDNLayer._advance_trace`` と同じ）。
    1 トークンで M <- J_t M + I_t、J_t = alpha_t (I - beta_t k_t k_t^T)。L トークン分をまとめて
    M <- G_{-1} M + sum_t G_t I_t、G_t = J_{L-1} ... J_{t+1}。k の感度は対角の近似で運ぶ。
    詰め物のトークンは J_t = I で、即時項は 0。"""
    H, dk, dv, cs, D = dims(base)
    h_all, conv, k, v, alpha, beta, a_pre = (
        aux["h_all"],
        aux["conv"],
        aux["k"],
        aux["v"],
        aux["alpha"],
        aux["beta"],
        aux["a_pre"],
    )
    L = k.shape[0]
    neg_A = -jnp.exp(base["A_log"])
    c_k = conv[:, H * dk : 2 * H * dk].reshape(L, H, dk)
    c_v = conv[:, 2 * H * dk :].reshape(L, H, dv)
    conv_k = base["conv"][H * dk : 2 * H * dk].reshape(H, dk, cs)
    conv_v = base["conv"][2 * H * dk :].reshape(H, dv, cs)

    def lift(target: str, x: jax.Array) -> jax.Array:
        """s A h (..., rank)。"""
        return scale * x @ frozen[target].T

    def conv_lift(target: str, conv_weight: jax.Array) -> jax.Array:
        """畳み込みの窓のトークンの s A h を、チャネルごとの畳み込みの重みで足したもの (L, H, C, rank)。"""
        lifted = lift(target, h_all)  # (cs - 1 + L, r)
        windows = jnp.stack([lifted[w : w + L] for w in range(cs)], -1)  # (L, r, cs)
        return jnp.einsum("hcw,lrw->lhcr", conv_weight, windows)

    # 各トークンを読む前の状態 S_{t-1} (L, H, d_k, d_v)
    def forward_step(S, inputs):
        a_t, b_t, k_t, v_t = inputs
        decayed = a_t[:, None, None] * S
        old_value = jnp.einsum("hkv,hk->hv", decayed, k_t)
        S_new = decayed + jnp.einsum("hk,hv->hkv", k_t, b_t[:, None] * (v_t - old_value))
        return S_new, S

    _, states = jax.lax.scan(forward_step, S_start, (alpha, beta, k, v))

    # 後ろのトークンのヤコビアンの積 G_t (L, H, d_k, d_k) と、全トークンの積 G_{-1}
    def backward_step(G, inputs):
        a_t, b_t, k_t = inputs
        Gk = jnp.einsum("hij,hj->hi", G, k_t)
        G_new = a_t[:, None, None] * (G - b_t[:, None, None] * Gk[..., None] * k_t[:, None, :])
        return G_new, G

    eye = jnp.broadcast_to(jnp.eye(dk, dtype=jnp.float32), (H, dk, dk))
    G_all, suffix = jax.lax.scan(backward_step, eye, (alpha, beta, k), reverse=True)
    Gk = jnp.einsum("lhij,lhj->lhi", suffix, k)
    sk = jnp.einsum("lhkv,lhk->lhv", states, k)  # S^T k
    residual = v - alpha[..., None] * sk
    rows = h_all[cs - 1 :]
    # v
    e_v = silu_grad(c_v)[..., None] * conv_lift("v", conv_v)
    immediate_v = jnp.einsum("lhi,lhjp->hijp", beta[..., None] * Gk, e_v)
    # a（詰め物のトークンは減衰が 1 でも d alpha / d pre が 0 にならないので消す）
    d_alpha = jnp.where(valid[:, None], alpha * neg_A * jax.nn.sigmoid(a_pre), 0.0)
    P = states - beta[..., None, None] * k[..., None] * sk[:, :, None, :]
    phi_a = d_alpha[..., None] * lift("a", rows)[:, None, :]
    immediate_a = jnp.einsum("lhij,lhp->hijp", jnp.einsum("lhik,lhkj->lhij", suffix, P), phi_a)
    # b
    phi_b = (beta * (1.0 - beta))[..., None] * lift("b", rows)[:, None, :]
    immediate_b = jnp.einsum("lhi,lhjp->hijp", Gk, residual[..., None] * phi_b[:, :, None, :])
    new = {}
    for target, immediate in (("v", immediate_v), ("a", immediate_a), ("b", immediate_b)):
        new[target] = jnp.einsum("hik,hkjp->hijp", G_all, trace[target]) + immediate
    # k（対角の近似）
    x_k = jax.nn.silu(c_k)
    n = jax.lax.rsqrt((x_k * x_k).sum(-1, keepdims=True) + 1e-6)  # (L, H, 1)
    Q_diag = n * (1.0 - k * k)
    SQ = n[..., None] * (states - k[..., None] * sk[:, :, None, :])
    coef = (
        beta[..., None, None] * residual[:, :, None, :] * Q_diag[..., None]
        - (alpha * beta)[..., None, None] * k[..., None] * SQ
    )
    f = silu_grad(c_k)[..., None] * conv_lift("k", conv_k)  # (L, H, d_k, r)
    d = alpha[..., None] * (1.0 - beta[..., None] * k * k)  # (L, H, d_k)
    inclusive = jnp.flip(jnp.cumprod(jnp.flip(d, 0), 0), 0)
    exclusive = jnp.concatenate([inclusive[1:], jnp.ones_like(d[:1])], 0)
    new["k"] = inclusive[0][:, :, None, None] * trace["k"] + jnp.einsum(
        "lhij,lhip->hijp", exclusive[..., None] * coef, f
    )
    return new


def stack_forward(
    bases: list[dict],
    frozens: list[dict],
    params: list[dict],
    scale: float,
    x: jax.Array,
    valid: jax.Array,
    length: jax.Array,
    states: list[tuple[jax.Array, jax.Array]],
    traces: list[dict],
) -> tuple[jax.Array, list, list]:
    """LoRA 付きの層を下から順に読む。最も上の層の出力 (L, D)、層ごとの次の (S, h)、層ごとの
    感度を進める量を返す。"""
    next_states, auxes = [], []
    for base, frozen, p, (S, h), trace in zip(bases, frozens, params, states, traces, strict=True):
        x, S_next, h_next, aux = forward(base, frozen, p, scale, x, valid, length, S, h, trace)
        next_states.append((S_next, h_next))
        auxes.append(aux)
    return x, next_states, auxes


def numpy_tree(tree):
    """チェックポイントに書くために、配列を numpy にしたもの。"""
    return jax.tree.map(np.asarray, tree)
