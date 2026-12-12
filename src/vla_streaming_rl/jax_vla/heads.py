# SPDX-License-Identifier: MIT
"""方策・行動価値・予測のヘッドの JAX 版。

それぞれ networks/modules の次のクラスと同じ計算をする（既定の config の組み合わせだけを移植している）。

- ``DiffusionPolicy``（policy_head.py）: x 予測の flow matching の方策と DACER2 の損失。
- ``MeanFlowPolicy``（policy_head.py）: 区間の終わりの時刻も入力して平均の速度を学ぶ方策。どちらを使うかは
  ``cfg["policy_kind"]`` が決める。
- ``TokenActionValueHead``（value_head.py）: 状態のトークンと行動のトークンを混ぜて読むスカラーの critic
  （``num_bins`` は 1 だけ）。
- ``MeanFlowPredictionHead``（prediction_head.py）: 次の状態を MeanFlow で生成する予測ヘッドと内発報酬。

乱数は明示的な鍵で引く。指数移動平均などの学習中に変わる統計は、パラメータとは別の ``stats`` で持つ。
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

from vla_streaming_rl.jax_vla import nn

sg = jax.lax.stop_gradient

# 割引率の特徴の幅と、拡散の時刻の特徴の幅（policy_head.py と同じ）
GAMMA_EMBEDDING_SIZE = 64
TIME_EMBEDDING_SIZE = 256


def gamma_list(gamma: float, multi_gammas: list[float]) -> list[float]:
    """補助の割引率を先に、主の割引率を最後に並べたもの。"""
    return list(multi_gammas) + [gamma]


def gamma_features(gamma: float, multi_gammas: list[float]) -> np.ndarray:
    """割引率ごとの方策を条件づける特徴 (num_gammas, GAMMA_EMBEDDING_SIZE)。"""
    gammas = np.asarray(gamma_list(gamma, multi_gammas), dtype=np.float32)
    horizon = np.log1p(1.0 / (1.0 - gammas))
    return nn.fourier_embeds_np(GAMMA_EMBEDDING_SIZE, horizon[:, None])[:, 0]


def repeat_over_gammas(x: jax.Array, features: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``x`` (B, ...) を割引率の数だけ並べた (B * G, ...) と、各行の割引率の特徴 (B * G, ...)。"""
    G = features.shape[0]
    return jnp.repeat(x, G, axis=0), jnp.tile(features, (x.shape[0], 1))


# ---------------------------------------------------------------- 方策


def timestep_embedding(t: jax.Array, dim: int) -> jax.Array:
    half = dim // 2
    freqs = jnp.exp(-math.log(10000.0) * jnp.arange(half, dtype=jnp.float32) / half)
    args = t[:, None] * freqs[None]
    return jnp.concatenate([jnp.cos(args), jnp.sin(args)], -1)


def init_policy(key: jax.Array, state_dim: int, action_dim: int, cfg: dict) -> dict:
    hidden_dim, block_num = cfg["policy_hidden_dim"], cfg["policy_block_num"]
    keys = jax.random.split(key, block_num + 5)
    time_embeddings = {
        "t1": nn.init_linear(keys[1], TIME_EMBEDDING_SIZE, TIME_EMBEDDING_SIZE),
        "t2": nn.init_linear(keys[2], TIME_EMBEDDING_SIZE, TIME_EMBEDDING_SIZE),
    }
    if cfg["policy_kind"] == "diffusion":
        pass
    elif cfg["policy_kind"] == "meanflow":
        # 区間の長さ t' - t の特徴
        time_embeddings["i1"] = nn.init_linear(keys[3], TIME_EMBEDDING_SIZE, TIME_EMBEDDING_SIZE)
        time_embeddings["i2"] = nn.init_linear(keys[4], TIME_EMBEDDING_SIZE, TIME_EMBEDDING_SIZE)
    else:
        assert False, cfg["policy_kind"]
    time_dim = TIME_EMBEDDING_SIZE * (len(time_embeddings) // 2)
    return {
        "fc_in": nn.init_linear(
            keys[0], state_dim + action_dim + time_dim + GAMMA_EMBEDDING_SIZE, hidden_dim
        ),
        "fc_mid": [nn.init_simba(k, hidden_dim, nn.init_linear) for k in keys[5:]],
        "fc_out": nn.init_zero_linear(hidden_dim, action_dim),
        **time_embeddings,
    }


def embed_time(first: dict, second: dict, t: jax.Array) -> jax.Array:
    return nn.linear(
        second, jax.nn.silu(nn.linear(first, timestep_embedding(t, TIME_EMBEDDING_SIZE)))
    )


def policy_forward(
    p: dict,
    a: jax.Array,
    t: jax.Array,
    t_end: jax.Array,
    state: jax.Array,
    feature: jax.Array,
    cfg: dict,
) -> jax.Array:
    """きれいな行動の予測 x (B, action_dim)。``t`` は行動 ``a`` の時刻 (B,)。

    diffusion では時刻 t の瞬間の速度が (x - a) / (1 - t) で、``t_end`` は使わない。meanflow では区間
    [t, t_end] の平均の速度が (x - a) / (1 - t)。
    """
    if cfg["policy_kind"] == "diffusion":
        time_features = [embed_time(p["t1"], p["t2"], t)]
    elif cfg["policy_kind"] == "meanflow":
        time_features = [embed_time(p["t1"], p["t2"], t), embed_time(p["i1"], p["i2"], t_end - t)]
    else:
        assert False, cfg["policy_kind"]
    x = nn.linear(p["fc_in"], jnp.concatenate([a, *time_features, state, feature], 1))
    for block in p["fc_mid"]:
        x = nn.simba(block, x)
    return jnp.tanh(nn.linear(p["fc_out"], nn.layer_norm(x, 1e-5)))


def denoise(p: dict, key: jax.Array, state: jax.Array, feature: jax.Array, cfg: dict) -> jax.Array:
    """状態 (B, state_dim) と割引率の特徴の行ごとの行動 (B, action_dim)。ノイズから denoising_time まで、
    diffusion では瞬間の速度の Euler 法で、meanflow では区間ごとの平均の速度で進む。"""
    x_t = jax.random.normal(key, (state.shape[0], cfg["action_dim"]))
    dt = cfg["denoising_time"] / cfg["denoising_steps"]
    time = 0.0
    for _ in range(cfg["denoising_steps"]):
        t = jnp.full(state.shape[0], time)
        pred = policy_forward(p, x_t, t, t + dt, state, feature, cfg)
        x_t = x_t + dt * (pred - x_t) / max(1e-4, 1.0 - time)
        time += dt
    return jnp.clip(x_t, -1.0, 1.0)


def get_action(
    p: dict, key: jax.Array, state: jax.Array, features: jax.Array, cfg: dict
) -> jax.Array:
    """主の割引率の方策の行動 (B, action_dim)。"""
    return denoise(
        p, key, state, jnp.broadcast_to(features[-1:], (state.shape[0], features.shape[1])), cfg
    )


def gamma_actions(
    p: dict, key: jax.Array, state: jax.Array, features: jax.Array, cfg: dict
) -> jax.Array:
    """割引率ごとの方策の行動 (B, G, action_dim)。最後が主の割引率。"""
    B, G = state.shape[0], features.shape[0]
    return denoise(p, key, *repeat_over_gammas(state, features), cfg).reshape(
        B, G, cfg["action_dim"]
    )


def actor_loss(
    policy: dict, value: dict, key: jax.Array, state: jax.Array, features: jax.Array, cfg: dict
):
    """価値を最大にする方策の損失と、DACER2 の速度への回帰。価値ヘッドのパラメータには勾配を流さない。

    回帰先は、diffusion では DACER2 の瞬間の速度 v そのもの、meanflow では v を瞬間の速度にした MeanFlow の
    恒等式 u = v + (t' - t) * du/dt（du/dt は t' を固定して流れに沿った微分）。
    """
    if cfg["policy_detach_state"]:
        state = sg(state)
    k_action, k_time, k_noise, k_end = jax.random.split(key, 4)
    action = gamma_actions(policy, k_action, state, features, cfg)
    B, G, A = action.shape
    policy_q = gamma_values(sg(value), state, action, cfg)
    loss_q = -policy_q.mean()

    eps = 1e-4
    t = jax.random.uniform(k_time, (B * G, 1)) * (1 - eps) + eps
    w_t = jnp.exp(0.4 * t - 1.8)
    actions = sg(action)
    q_grad = jax.grad(lambda a: gamma_values(value, sg(state), a, cfg).sum())(actions)
    q_grad = sg(q_grad).reshape(B * G, A)
    flat = actions.reshape(B * G, A)
    noise = jnp.clip(jax.random.normal(k_noise, flat.shape), -3.0, 3.0)
    a_t = (1.0 - t) * noise + t * flat
    v = (1 - t) / t * q_grad + 1 / t * flat
    v = w_t * v / (jnp.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
    state_rep, feature_rep = repeat_over_gammas(state, features)
    if cfg["policy_kind"] == "diffusion":
        t_end = t
        target = a_t + (1 - t) * v
        loss_name = "dacer_loss"
    elif cfg["policy_kind"] == "meanflow":
        t_end = t + jax.random.uniform(k_end, t.shape) * (1.0 - t)
        # 予測 x の、流れに沿った t の微分。平均の速度 u = (x - a_t) / (1 - t) の微分は
        # (1 - t) * du/dt = dx/dt - v + u なので、行動の空間での回帰先は
        # a_t + (1 - t) * (v + (t' - t) * du/dt) = a_t + (1 - t) * v + (t' - t) * (dx/dt - v + u)
        pred_now, dpred_dt = jax.jvp(
            lambda a_, t_: policy_forward(
                sg(policy), a_, t_[:, 0], t_end[:, 0], sg(state_rep), feature_rep, cfg
            ),
            (a_t, t),
            (v, jnp.ones_like(t)),
        )
        u_now = (pred_now - a_t) / (1.0 - t)
        target = a_t + (1 - t) * v + (t_end - t) * (dpred_dt - v + u_now)
        loss_name = "mean_flow_loss"
    else:
        assert False, cfg["policy_kind"]
    pred = policy_forward(policy, a_t, t[:, 0], t_end[:, 0], state_rep, feature_rep, cfg)
    regression_loss = jnp.mean((pred - sg(target)) ** 2)
    info = {"actor_loss": loss_q, loss_name: regression_loss, "policy_q": policy_q.mean()}
    return loss_q + cfg["policy_loss_weight"] * regression_loss, info


# ---------------------------------------------------------------- 行動価値


def init_value(key: jax.Array, state_dim: int, action_dim: int, cfg: dict) -> dict:
    token_dim = cfg["token_dim"]
    tokens_num = state_dim // token_dim + action_dim
    num_gammas = len(gamma_list(cfg["gamma"], cfg["multi_gammas"]))
    keys = jax.random.split(key, 1 + cfg["value_block_num"] + cfg["value_mixer_layers"])
    blocks = keys[1 : 1 + cfg["value_block_num"]]
    mixers = keys[1 + cfg["value_block_num"] :]
    return {
        "fc_in": nn.init_xavier_linear(
            keys[0], tokens_num * token_dim + action_dim, cfg["value_hidden_dim"]
        ),
        "fc_mid": [
            nn.init_simba(k, cfg["value_hidden_dim"], nn.init_xavier_linear) for k in blocks
        ],
        "fc_out": nn.init_zero_linear(cfg["value_hidden_dim"], num_gammas),
        "token_position": jnp.zeros((tokens_num, token_dim)),
        "token_mixer": [
            nn.init_spatial_block(k, token_dim, cfg["value_mixer_layer_scale_init"]) for k in mixers
        ],
    }


def value_forward(p: dict, x: jax.Array, a: jax.Array, cfg: dict) -> jax.Array:
    """割引率ごとの行動価値 (B, num_gammas)。"""
    B = x.shape[0]
    token_dim = cfg["token_dim"]
    state_tokens = nn.layer_norm(x, 1e-5).reshape(B, -1, token_dim)
    tokens = (
        jnp.concatenate([state_tokens, nn.fourier_embeds(token_dim, a)], 1) + p["token_position"]
    )
    for block in p["token_mixer"]:
        tokens = nn.spatial_block(block, tokens, cfg["value_mixer_heads"])
    h = nn.linear(p["fc_in"], jnp.concatenate([tokens.reshape(B, -1), a], 1))
    for block in p["fc_mid"]:
        h = nn.simba(block, h)
    return nn.linear(p["fc_out"], h)


def gamma_values(p: dict, x: jax.Array, actions: jax.Array, cfg: dict) -> jax.Array:
    """割引率ごとの方策の行動 (B, G, action_dim) を、それぞれの割引率の価値で評価した値 (B, G)。"""
    B, G = actions.shape[:2]
    values = value_forward(p, jnp.repeat(x, G, axis=0), actions.reshape(B * G, -1), cfg)
    return jnp.diagonal(values.reshape(B, G, G), axis1=1, axis2=2)


def critic_loss(
    p: dict, state: jax.Array, action: jax.Array, target: jax.Array, weights: jax.Array, cfg: dict
):
    """重要度の重みを掛けた二乗の TD 誤差と、優先度に使う TD 誤差 (B,)。"""
    if cfg["value_detach_state"]:
        state = sg(state)
    values = value_forward(p, state, action, cfg)
    current = values.mean(1)
    loss = jnp.mean(weights * jnp.mean((values - target) ** 2, 1))
    delta = target.mean(1) - current
    info = {
        "delta": delta.mean(),
        "critic_loss": loss,
        "curr_critic_value": current.mean(),
        "target_value": target.mean(),
        "value_range": jnp.float32(1.0),
        "td_error_abs": jnp.abs(delta).mean(),
        "is_weight_mean": weights.mean(),
    }
    return loss, info, sg(delta)


# ---------------------------------------------------------------- MeanFlow の予測


MEANFLOW_EMA_RATE = 0.01


def init_meanflow(key: jax.Array, state_dim: int, action_dim: int, cfg: dict) -> tuple[dict, dict]:
    """パラメータと、標準化に使う指数移動平均の統計。"""
    token_dim, width = cfg["pred_token_dim"], cfg["pred_width"]
    tokens_num = state_dim // token_dim
    keys = jax.random.split(key, 4 + cfg["pred_block_num"])
    params = {
        "state_in": nn.init_linear(keys[0], token_dim, width),
        "target_in": nn.init_linear(keys[1], token_dim, width),
        "state_position": jnp.zeros((tokens_num, width)),
        "target_position": jnp.zeros((tokens_num, width)),
        "cond1": nn.init_linear(keys[2], 2 * width + action_dim, width),
        "cond2": nn.init_linear(keys[3], width, width),
        "blocks": [nn.init_timm_block(k, width) for k in keys[4:]],
        "norm": nn.init_layer_norm(width),
        "out_u": nn.init_zero_linear(width, token_dim),
        "out_v": nn.init_zero_linear(width, token_dim),
    }
    stats = {
        "target_mean": jnp.zeros(state_dim),
        "target_var": jnp.ones(state_dim),
        "error_mean": jnp.zeros(()),
        "error_var": jnp.ones(()),
    }
    return params, stats


def time_features(time: jax.Array, width: int) -> jax.Array:
    half = width // 2
    freqs = jnp.exp(-math.log(1000.0) * jnp.arange(half, dtype=jnp.float32) / half)
    angles = time[:, None] * 1000.0 * freqs[None]
    return jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], -1)


def velocities(
    p: dict,
    state: jax.Array,
    action: jax.Array,
    noisy: jax.Array,
    t: jax.Array,
    r: jax.Array,
    cfg: dict,
):
    """状態のトークン (B, n, token_dim)、行動、ノイズを混ぜた予測先、時刻 t, r (B,) から、平均の速度 u と
    瞬間の速度 v。"""
    width = cfg["pred_width"]
    condition = jnp.concatenate([time_features(t, width), time_features(t - r, width), action], -1)
    condition = nn.linear(p["cond2"], jax.nn.silu(nn.linear(p["cond1"], condition)))
    x = jnp.concatenate(
        [
            nn.linear(p["state_in"], state) + p["state_position"],
            nn.linear(p["target_in"], noisy) + p["target_position"] + condition[:, None],
        ],
        1,
    )
    for block in p["blocks"]:
        x = nn.timm_block(block, x, cfg["pred_heads"])
    hidden = nn.affine_layer_norm(p["norm"], x[:, state.shape[1] :], 1e-5)
    return nn.linear(p["out_u"], hidden), nn.linear(p["out_v"], hidden)


def adaptive_l2(error: jax.Array, c: float) -> jax.Array:
    squared = jnp.mean(error**2, (1, 2))
    return squared / (sg(squared) + c)


def collapse_info(state: jax.Array, target: jax.Array) -> dict:
    """バッチでの状態の次元ごとの標準偏差の平均と実効階数、目標の次元ごとの分散の平均。"""
    state = sg(state)
    centered = state - state.mean(0, keepdims=True)
    singular_values = jnp.linalg.svd(centered, compute_uv=False)
    p = singular_values / jnp.maximum(singular_values.sum(), 1e-12)
    entropy = -(p * jnp.log(jnp.maximum(p, 1e-12))).sum()
    return {
        "seq_state_std": state.std(0, ddof=1).mean(),
        "seq_state_effective_rank": jnp.exp(entropy),
        "seq_td_target_var": target.var(0, ddof=1).mean(),
    }


def lerp(start: jax.Array, end: jax.Array, weight: float) -> jax.Array:
    return start + weight * (end - start)


def meanflow_loss(
    p: dict,
    stats: dict,
    key: jax.Array,
    state: jax.Array,
    action: jax.Array,
    next_state: jax.Array,
    cfg: dict,
):
    """MeanFlow の損失、記録、遷移ごとの内発報酬 (B,)、進めた統計。"""
    B = state.shape[0]
    n, token_dim = state.shape[1] // cfg["pred_token_dim"], cfg["pred_token_dim"]
    next_state = sg(next_state)
    target_mean, target_var = stats["target_mean"], stats["target_var"]
    if B > 1:
        target_mean = lerp(target_mean, next_state.mean(0), MEANFLOW_EMA_RATE)
        target_var = lerp(target_var, next_state.var(0, ddof=1), MEANFLOW_EMA_RATE)
    target = ((next_state - target_mean) / jnp.sqrt(target_var + 1e-4)).reshape(B, n, token_dim)
    k_time, k_noise, k_start = jax.random.split(key, 3)
    samples = jax.nn.sigmoid(jax.random.normal(k_time, (B, 2)) * cfg["time_sigma"] + cfg["time_mu"])
    t, r = samples.max(1), samples.min(1)
    noise = jax.random.normal(k_noise, target.shape)
    level = t[:, None, None]
    noisy = (1.0 - level) * target + level * noise
    velocity = noise - target
    tokens = state.reshape(B, n, token_dim)
    frozen_tokens, frozen = sg(tokens), sg(p)
    _, v_now = velocities(frozen, frozen_tokens, action, noisy, t, r, cfg)
    _, dudt = jax.jvp(
        lambda z_, t_, r_: velocities(frozen, frozen_tokens, action, z_, t_, r_, cfg)[0],
        (noisy, t, r),
        (v_now, jnp.ones_like(t), jnp.zeros_like(r)),
    )
    u, v = velocities(p, tokens, action, noisy, t, r, cfg)
    mean_loss = adaptive_l2(u + (t - r)[:, None, None] * sg(dudt) - velocity, cfg["adaptive_c"])
    flow_loss = adaptive_l2(v - velocity, cfg["adaptive_c"])
    loss = cfg["pred_loss_weight"] * (mean_loss + flow_loss).mean()

    start = jax.random.normal(k_start, target.shape)
    ones, zeros = jnp.ones_like(t), jnp.zeros_like(t)
    generated = start - velocities(frozen, frozen_tokens, action, start, ones, zeros, cfg)[0]
    error = jnp.mean((generated - target) ** 2, (1, 2))
    intrinsic = (
        cfg["intrinsic_reward_weight"]
        * (error - stats["error_mean"])
        / jnp.sqrt(stats["error_var"] + 1e-8)
    )
    error_mean = lerp(stats["error_mean"], error.mean(), MEANFLOW_EMA_RATE)
    error_var = lerp(stats["error_var"], jnp.mean((error - error_mean) ** 2), MEANFLOW_EMA_RATE)
    info = {
        "seq_loss": loss,
        "seq_mean_flow_loss": mean_loss.mean(),
        "seq_flow_loss": flow_loss.mean(),
        "seq_velocity_error": jnp.mean((sg(v) - velocity) ** 2),
        "seq_sample_error": error.mean(),
        "intrinsic_reward": intrinsic.mean(),
    }
    if B > 1:
        info.update(collapse_info(state, next_state))
    new_stats = {
        "target_mean": target_mean,
        "target_var": target_var,
        "error_mean": error_mean,
        "error_var": error_var,
    }
    return loss, info, sg(intrinsic), new_stats
