# SPDX-License-Identifier: MIT
"""方策・行動価値・予測のヘッド。どれを使うかは config の ``kind`` から決めた ``cfg["policy_kind"]`` /
``cfg["value_kind"]`` / ``cfg["prediction_kind"]`` が決める。

- 方策: MeanFlow の 1 ステップの方策（meanflow）と、tanh でつぶしたガウス分布の方策（tanh）。
- 行動価値: 状態と行動をつないで MLP に通すもの（mlp）と、SimbaV2 の超球面上のもの（hyperspherical）。
  ``num_bins`` が 2 以上なら HL-Gauss の分布の critic。
- 予測: 次の状態を MeanFlow で生成するもの（meanflow）と、TD-JEPA（latent_td）と、次の画像の凍結した
  VAE の潜在を MeanFlow で生成するもの（video、π1 の動画予測の補助の損失）。

乱数は明示的な鍵で引く。勾配では学習しないが学習中に変わるもの（指数移動平均の統計、温度、分布の critic の
値の範囲、入力の正規化の統計、目標の予測器）は、パラメータとは別の ``stats`` で持つ。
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


def sparse_init(key: jax.Array, tree, sparsity: float):
    """``apply_one_shot_pruning``（SparseInit）: 木の中の線形写像の重み ``w`` (out, in) のそれぞれで、出力の
    ユニットごとに入力の ``sparsity`` の割合を乱数で選んで 0 にする。初期化のときに 1 回だけ掛ける。"""
    if sparsity == 0.0:
        return tree
    paths = [path for path, _ in jax.tree_util.tree_leaves_with_path(tree)]
    keys = iter(jax.random.split(key, len(paths)))

    def prune(path, leaf):
        k = next(keys)
        name = path[-1].key if isinstance(path[-1], jax.tree_util.DictKey) else None
        if name != "w" or leaf.ndim != 2:
            return leaf
        out_dim, fan_in = leaf.shape
        zeros = int(sparsity * fan_in)
        order = jnp.argsort(jax.random.uniform(k, (out_dim, fan_in)), axis=1)
        mask = jnp.ones((out_dim, fan_in)).at[jnp.arange(out_dim)[:, None], order[:, :zeros]].set(0)
        return leaf * mask

    return jax.tree_util.tree_map_with_path(prune, tree)


# ---------------------------------------------------------------- 方策


def timestep_embedding(t: jax.Array, dim: int) -> jax.Array:
    half = dim // 2
    freqs = jnp.exp(-math.log(10000.0) * jnp.arange(half, dtype=jnp.float32) / half)
    args = t[:, None] * freqs[None]
    return jnp.concatenate([jnp.cos(args), jnp.sin(args)], -1)


def embed_time(first: dict, second: dict, t: jax.Array) -> jax.Array:
    return nn.linear(
        second, jax.nn.silu(nn.linear(first, timestep_embedding(t, TIME_EMBEDDING_SIZE)))
    )


def init_policy(key: jax.Array, state_dim: int, action_dim: int, cfg: dict) -> tuple[dict, dict]:
    """方策のパラメータと、学習中に変わる状態（tanh の温度）。"""
    hidden_dim, block_num = cfg["policy_hidden_dim"], cfg["policy_block_num"]
    k_sparse, key = jax.random.split(key)
    keys = jax.random.split(key, block_num + 5)
    blocks = [nn.init_simba(k, hidden_dim, nn.init_linear) for k in keys[5:]]
    if cfg["policy_kind"] == "meanflow":
        params = {
            "fc_in": nn.init_linear(
                keys[0],
                state_dim + action_dim + 2 * TIME_EMBEDDING_SIZE + GAMMA_EMBEDDING_SIZE,
                hidden_dim,
            ),
            "fc_mid": blocks,
            "fc_out": nn.init_zero_linear(hidden_dim, action_dim),
            # 時刻 t の特徴
            "t1": nn.init_linear(keys[1], TIME_EMBEDDING_SIZE, TIME_EMBEDDING_SIZE),
            "t2": nn.init_linear(keys[2], TIME_EMBEDDING_SIZE, TIME_EMBEDDING_SIZE),
            # 区間の長さ t' - t の特徴
            "i1": nn.init_linear(keys[3], TIME_EMBEDDING_SIZE, TIME_EMBEDDING_SIZE),
            "i2": nn.init_linear(keys[4], TIME_EMBEDDING_SIZE, TIME_EMBEDDING_SIZE),
        }
        stats = {}
    elif cfg["policy_kind"] == "tanh":
        log_std = nn.init_linear(keys[1], hidden_dim, action_dim)
        params = {
            "fc_in": nn.init_linear(keys[0], state_dim + GAMMA_EMBEDDING_SIZE, hidden_dim),
            "fc_mid": blocks,
            # 平均は行動の範囲の中央から、広がりは 1 から始める
            "fc_mean": nn.init_zero_linear(hidden_dim, action_dim),
            "fc_log_std": {"w": log_std["w"], "b": jnp.zeros(action_dim)},
        }
        stats = {"log_temperature": jnp.asarray(math.log(cfg["init_temperature"]), jnp.float32)}
    else:
        assert False, cfg["policy_kind"]
    return sparse_init(k_sparse, params, cfg["policy_sparsity"]), stats


def policy_forward(
    p: dict, a: jax.Array, t: jax.Array, t_end: jax.Array, state: jax.Array, feature: jax.Array
) -> jax.Array:
    """MeanFlow の方策の、きれいな行動の予測 x (B, action_dim)。``t`` は行動 ``a`` の時刻 (B,)、``t_end`` は
    区間の終わりの時刻 (B,)。区間 [t, t_end] の平均の速度は (x - a) / (1 - t)。"""
    t_emb = embed_time(p["t1"], p["t2"], t)
    interval_emb = embed_time(p["i1"], p["i2"], t_end - t)
    x = nn.linear(p["fc_in"], jnp.concatenate([a, t_emb, interval_emb, state, feature], 1))
    for block in p["fc_mid"]:
        x = nn.simba(block, x)
    return jnp.tanh(nn.linear(p["fc_out"], nn.layer_norm(x, 1e-5)))


def denoise(p: dict, key: jax.Array, state: jax.Array, feature: jax.Array, cfg: dict) -> jax.Array:
    """MeanFlow の方策の、状態 (B, state_dim) と割引率の特徴の行ごとの行動 (B, action_dim)。ノイズから
    denoising_time まで、区間ごとの平均の速度で進む。"""
    x_t = jax.random.normal(key, (state.shape[0], cfg["action_dim"]))
    dt = cfg["denoising_time"] / cfg["denoising_steps"]
    time = 0.0
    for _ in range(cfg["denoising_steps"]):
        t = jnp.full(state.shape[0], time)
        pred = policy_forward(p, x_t, t, t + dt, state, feature)
        x_t = x_t + dt * (pred - x_t) / max(1e-4, 1.0 - time)
        time += dt
    return jnp.clip(x_t, -1.0, 1.0)


LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0
LOG_TEMPERATURE_MIN, LOG_TEMPERATURE_MAX = -10.0, 2.0


def tanh_distribution(p: dict, state: jax.Array, feature: jax.Array) -> tuple[jax.Array, jax.Array]:
    """tanh の方策のガウス分布の平均と対数標準偏差 (B, action_dim)。"""
    x = nn.linear(p["fc_in"], jnp.concatenate([state, feature], -1))
    for block in p["fc_mid"]:
        x = nn.simba(block, x)
    x = nn.layer_norm(x, 1e-5)
    log_std = jnp.clip(nn.linear(p["fc_log_std"], x), LOG_STD_MIN, LOG_STD_MAX)
    return nn.linear(p["fc_mean"], x), log_std


def tanh_sample(p: dict, key: jax.Array, state: jax.Array, feature: jax.Array):
    """再パラメータ化した 1 回のサンプル。行動、その対数密度 (B,)、ガウス分布の平均と対数標準偏差。
    tanh の補正は、飽和しても下に抜けない 2 * (log 2 - u - softplus(-2u)) の形で書く。"""
    mean, log_std = tanh_distribution(p, state, feature)
    noise = jax.random.normal(key, mean.shape)
    pre_tanh = mean + noise * jnp.exp(log_std)
    log_prob = (
        -0.5 * noise**2
        - log_std
        - 0.5 * math.log(2 * math.pi)
        - 2.0 * (math.log(2.0) - pre_tanh - jax.nn.softplus(-2.0 * pre_tanh))
    ).sum(-1)
    return jnp.tanh(pre_tanh), log_prob, mean, log_std


def sample_actions(p: dict, key: jax.Array, state: jax.Array, feature: jax.Array, cfg: dict):
    """状態 (B, state_dim) と割引率の特徴の行ごとの方策の行動 (B, action_dim)。"""
    if cfg["policy_kind"] == "meanflow":
        return denoise(p, key, state, feature, cfg)
    elif cfg["policy_kind"] == "tanh":
        return tanh_sample(p, key, state, feature)[0]
    else:
        assert False, cfg["policy_kind"]


def get_action(
    p: dict, key: jax.Array, state: jax.Array, features: jax.Array, cfg: dict
) -> jax.Array:
    """主の割引率の方策の行動 (B, action_dim)。"""
    feature = jnp.broadcast_to(features[-1:], (state.shape[0], features.shape[1]))
    return sample_actions(p, key, state, feature, cfg)


def gamma_actions(
    p: dict, key: jax.Array, state: jax.Array, features: jax.Array, cfg: dict
) -> jax.Array:
    """割引率ごとの方策の行動 (B, G, action_dim)。最後が主の割引率。"""
    B, G = state.shape[0], features.shape[0]
    return sample_actions(p, key, *repeat_over_gammas(state, features), cfg).reshape(
        B, G, cfg["action_dim"]
    )


def meanflow_actor_loss(
    policy: dict,
    value: dict,
    value_stats: dict,
    key: jax.Array,
    state: jax.Array,
    features: jax.Array,
    cfg: dict,
):
    """価値を最大にする方策の損失と、DACER2 の速度 v を瞬間の速度にした MeanFlow の恒等式
    u = v + (t' - t) * du/dt（du/dt は t' を固定して流れに沿った微分）への回帰。"""
    k_action, k_time, k_noise, k_end = jax.random.split(key, 4)
    action = gamma_actions(policy, k_action, state, features, cfg)
    B, G, A = action.shape
    policy_q, value_stats = gamma_values(sg(value), value_stats, state, action, cfg)
    loss_q = -policy_q.mean()

    eps = 1e-4
    t = jax.random.uniform(k_time, (B * G, 1)) * (1 - eps) + eps
    w_t = jnp.exp(0.4 * t - 1.8)
    actions = sg(action)
    q_grad, value_stats = jax.grad(
        lambda a: _sum_first(gamma_values(value, value_stats, sg(state), a, cfg)), has_aux=True
    )(actions)
    q_grad = sg(q_grad).reshape(B * G, A)
    flat = actions.reshape(B * G, A)
    noise = jnp.clip(jax.random.normal(k_noise, flat.shape), -3.0, 3.0)
    a_t = (1.0 - t) * noise + t * flat
    v = (1 - t) / t * q_grad + 1 / t * flat
    v = w_t * v / (jnp.linalg.norm(v, axis=1, keepdims=True) + 1e-8)
    state_rep, feature_rep = repeat_over_gammas(state, features)
    t_end = t + jax.random.uniform(k_end, t.shape) * (1.0 - t)
    # 予測 x の、流れに沿った t の微分。平均の速度 u = (x - a_t) / (1 - t) の微分は
    # (1 - t) * du/dt = dx/dt - v + u なので、行動の空間での回帰先は
    # a_t + (1 - t) * (v + (t' - t) * du/dt) = a_t + (1 - t) * v + (t' - t) * (dx/dt - v + u)
    pred_now, dpred_dt = jax.jvp(
        lambda a_, t_: policy_forward(
            sg(policy), a_, t_[:, 0], t_end[:, 0], sg(state_rep), feature_rep
        ),
        (a_t, t),
        (v, jnp.ones_like(t)),
    )
    u_now = (pred_now - a_t) / (1.0 - t)
    target = sg(a_t + (1 - t) * v + (t_end - t) * (dpred_dt - v + u_now))
    pred = policy_forward(policy, a_t, t[:, 0], t_end[:, 0], state_rep, feature_rep)
    mean_flow_loss = jnp.mean((pred - target) ** 2)
    info = {"actor_loss": loss_q, "mean_flow_loss": mean_flow_loss, "policy_q": policy_q.mean()}
    return loss_q + cfg["mean_flow_loss_weight"] * mean_flow_loss, info, value_stats


def _sum_first(pair):
    values, aux = pair
    return values.sum(), aux


def tanh_actor_loss(
    policy: dict,
    value: dict,
    policy_stats: dict,
    value_stats: dict,
    key: jax.Array,
    state: jax.Array,
    features: jax.Array,
    cfg: dict,
):
    """SAC の actor の損失と、温度の 1 ステップ。温度は損失の勾配ではなく、
    -log_temperature * (log_prob + target_entropy) の勾配降下で先に進める。"""
    B, G, A = state.shape[0], features.shape[0], cfg["action_dim"]
    action, log_prob, mean, log_std = tanh_sample(policy, key, *repeat_over_gammas(state, features))
    target_entropy = -cfg["target_entropy_scale"] * A
    log_temperature = jnp.clip(
        policy_stats["log_temperature"]
        + cfg["temperature_lr"] * (sg(log_prob).mean() + target_entropy),
        LOG_TEMPERATURE_MIN,
        LOG_TEMPERATURE_MAX,
    )
    temperature = jnp.exp(log_temperature)
    policy_q, value_stats = gamma_values(
        sg(value), value_stats, state, action.reshape(B, G, A), cfg
    )
    policy_q = policy_q.reshape(-1)
    loss = (temperature * log_prob - policy_q).mean()
    squashed_mean, std = jnp.tanh(sg(mean)), jnp.exp(sg(log_std))
    info = {
        "actor_loss": loss,
        "policy_q": policy_q.mean(),
        "entropy": -log_prob.mean(),
        "temperature": temperature,
        **{f"policy_mean_{i}": squashed_mean[:, i].mean() for i in range(A)},
        **{f"policy_std_{i}": std[:, i].mean() for i in range(A)},
        "policy_saturation": (jnp.abs(squashed_mean) > 0.95).astype(jnp.float32).mean(),
    }
    return loss, info, {"log_temperature": log_temperature}, value_stats


def actor_loss(
    policy: dict,
    value: dict,
    policy_stats: dict,
    value_stats: dict,
    key: jax.Array,
    state: jax.Array,
    features: jax.Array,
    cfg: dict,
):
    """方策の損失、記録、進めた方策の状態と価値ヘッドの状態。価値ヘッドのパラメータには勾配を流さない。"""
    if cfg["policy_detach_state"]:
        state = sg(state)
    if cfg["policy_kind"] == "meanflow":
        loss, info, value_stats = meanflow_actor_loss(
            policy, value, value_stats, key, state, features, cfg
        )
        return loss, info, policy_stats, value_stats
    elif cfg["policy_kind"] == "tanh":
        return tanh_actor_loss(policy, value, policy_stats, value_stats, key, state, features, cfg)
    else:
        assert False, cfg["policy_kind"]


# ---------------------------------------------------------------- 行動価値

# 分布の critic のビンが覆う値の範囲の半幅（value_head.py の DISTRIBUTIONAL_VALUE_RANGE）
DISTRIBUTIONAL_VALUE_RANGE = 10.0
# HL-Gauss のガウスの標準偏差の、ビンの幅に対する比（hl_gauss_pytorch の既定）
HL_GAUSS_SIGMA_TO_BIN_RATIO = 2.0
RSNORM_EPS = 1e-5


def normalize(x: jax.Array) -> jax.Array:
    """``F.normalize``: 最後の軸の ℓ2 ノルムを 1 にする。"""
    return x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def init_normed_linear(key: jax.Array, in_features: int, out_features: int) -> jax.Array:
    """``NormedLinear``: 直交の初期化をして、出力のユニットごとにノルムを 1 にした重み (out, in)。"""
    w = jax.nn.initializers.orthogonal()(key, (out_features, in_features), jnp.float32)
    return normalize(w)


def normed_linear(w: jax.Array, x: jax.Array) -> jax.Array:
    return x @ normalize(w).T


def init_value(key: jax.Array, state_dim: int, action_dim: int, cfg: dict) -> tuple[dict, dict]:
    """価値ヘッドのパラメータと、学習中に変わる状態（割引率ごとの値の範囲と、入力の正規化の統計）。"""
    num_gammas = len(gamma_list(cfg["gamma"], cfg["multi_gammas"]))
    num_bins = cfg["num_bins"]
    hidden_dim, block_num = cfg["value_hidden_dim"], cfg["value_block_num"]
    out_dim = num_gammas * num_bins
    k_sparse, key = jax.random.split(key)
    # 分布の critic は、初めから収益の上限を覆う幅にして、範囲が学習の途中で広がらないようにする
    stats = {"ranges": jnp.full(num_gammas, DISTRIBUTIONAL_VALUE_RANGE if num_bins > 1 else 1.0)}
    if cfg["value_kind"] == "mlp":
        keys = jax.random.split(key, 1 + block_num)
        params = sparse_init(
            k_sparse,
            {
                "fc_in": nn.init_xavier_linear(keys[0], state_dim + action_dim, hidden_dim),
                "fc_mid": [nn.init_simba(k, hidden_dim, nn.init_xavier_linear) for k in keys[1:]],
                "fc_out": nn.init_zero_linear(hidden_dim, out_dim),
            },
            cfg["value_sparsity"],
        )
    elif cfg["value_kind"] == "hyperspherical":
        in_dim = state_dim + action_dim
        keys = jax.random.split(key, 3 + 2 * block_num)
        # scaler は学習の刻み（scale）で持ち、順伝播で init / scale を掛ける（SimbaV2 の Scaler）
        scaler = math.sqrt(2.0 / hidden_dim)
        params = {
            "embed_w": init_normed_linear(keys[0], in_dim + 1, hidden_dim),
            "embed_scaler": jnp.full(hidden_dim, scaler),
            "blocks": [
                {
                    "w1": init_normed_linear(keys[3 + 2 * i], hidden_dim, 4 * hidden_dim),
                    "scaler": jnp.full(4 * hidden_dim, scaler / 2.0),
                    "w2": init_normed_linear(keys[4 + 2 * i], 4 * hidden_dim, hidden_dim),
                    "alpha": jnp.full(hidden_dim, 1.0 / math.sqrt(hidden_dim)),
                }
                for i in range(block_num)
            ],
            "value_w1": init_normed_linear(keys[1], hidden_dim, hidden_dim),
            "value_scaler": jnp.ones(hidden_dim),
            "value_w2": init_normed_linear(keys[2], hidden_dim, out_dim),
            "value_bias": jnp.zeros(out_dim),
        }
        stats["rsnorm"] = {
            "count": jnp.zeros(()),
            "mean": jnp.zeros(in_dim),
            "var": jnp.ones(in_dim),
        }
    else:
        assert False, cfg["value_kind"]
    return params, stats


def rsnorm_update(rs: dict, x: jax.Array) -> dict:
    """``RSNorm._update``: 入力 (B, dim) で、次元ごとの平均と分散の通算の統計を進める。"""
    batch_count = x.shape[0]
    batch_mean = x.mean(0)
    batch_var = x.var(0)
    new_count = rs["count"] + batch_count
    delta = batch_mean - rs["mean"]
    mean = rs["mean"] + delta * (batch_count / new_count)
    m2 = (
        rs["var"] * rs["count"]
        + batch_var * batch_count
        + delta**2 * (rs["count"] * batch_count / new_count)
    )
    return {"count": new_count, "mean": mean, "var": m2 / new_count}


def value_logits(
    p: dict, stats: dict, x: jax.Array, a: jax.Array, cfg: dict
) -> tuple[jax.Array, dict]:
    """割引率ごとの行動価値の出力 (B, num_gammas, num_bins) と、進めた価値ヘッドの状態。

    hyperspherical は入力の正規化の統計を持ち、``cfg["training"]`` なら読むたびにその入力で統計を進めて
    から正規化する。ほかは状態を変えない。"""
    B = x.shape[0]
    if cfg["value_kind"] == "mlp":
        h = nn.linear(p["fc_in"], jnp.concatenate([x, a], 1))
        for block in p["fc_mid"]:
            h = nn.simba(block, h)
        flat = nn.linear(p["fc_out"], nn.layer_norm(h, 1e-5))
    elif cfg["value_kind"] == "hyperspherical":
        h = jnp.concatenate([x, a], 1)
        rs = stats["rsnorm"]
        if cfg["training"]:
            rs = rsnorm_update(rs, sg(h))
            stats = {**stats, "rsnorm": rs}
        h = (h - rs["mean"]) / jnp.sqrt(rs["var"] + RSNORM_EPS)
        # 定数の座標を足してからノルムを 1 にして、元の大きさを残す（SimbaV2 の式 9）
        h = normalize(jnp.concatenate([h, jnp.full((B, 1), 3.0)], -1))
        h = normalize(p["embed_scaler"] * normed_linear(p["embed_w"], h))
        alpha_forward = math.sqrt(cfg["value_hidden_dim"]) / (cfg["value_block_num"] + 1)
        for block in p["blocks"]:
            y = jax.nn.relu(block["scaler"] * normed_linear(block["w1"], h)) + 1e-8
            y = normalize(normed_linear(block["w2"], y))
            h = normalize(h + block["alpha"] * alpha_forward * (y - h))
        v = p["value_scaler"] * normed_linear(p["value_w1"], h)
        flat = normed_linear(p["value_w2"], v) + p["value_bias"]
    else:
        assert False, cfg["value_kind"]
    return flat.reshape(B, -1, cfg["num_bins"]), stats


def hl_gauss_support(num_bins: int) -> tuple[jax.Array, jax.Array, float]:
    """HL-Gauss の [-1, 1] の台（ビンの境界 num_bins + 1 個）、ビンの中心、ガウスの標準偏差。"""
    support = jnp.linspace(-1.0, 1.0, num_bins + 1)
    centers = (support[:-1] + support[1:]) / 2
    sigma = HL_GAUSS_SIGMA_TO_BIN_RATIO * 2.0 / num_bins
    return support, centers, sigma


def hl_gauss_probs(target: jax.Array, num_bins: int) -> jax.Array:
    """[-1, 1] に正規化した目標 (...,) を、それを中心とするガウスがビンごとに持つ確率 (..., num_bins) にする。"""
    support, _, sigma = hl_gauss_support(num_bins)
    target = jnp.clip(target, -1.0, 1.0)
    cdf = jax.scipy.special.erf((support - target[..., None]) / (math.sqrt(2.0) * sigma))
    z = cdf[..., -1] - cdf[..., 0]
    return (cdf[..., 1:] - cdf[..., :-1]) / jnp.maximum(z, 1e-10)[..., None]


def to_values(logits: jax.Array, ranges: jax.Array, cfg: dict) -> jax.Array:
    """出力 (B, num_gammas, num_bins) から、割引率ごとの値 (B, num_gammas)。"""
    if cfg["num_bins"] > 1:
        _, centers, _ = hl_gauss_support(cfg["num_bins"])
        normalized = (jax.nn.softmax(logits, -1) * centers).sum(-1)
    else:
        normalized = logits[..., 0]
    return normalized * ranges


def value_forward(
    p: dict, stats: dict, x: jax.Array, a: jax.Array, cfg: dict
) -> tuple[jax.Array, dict]:
    """割引率ごとの行動価値 (B, num_gammas) と、進めた価値ヘッドの状態。"""
    logits, stats = value_logits(p, stats, x, a, cfg)
    return to_values(logits, stats["ranges"], cfg), stats


def gamma_values(
    p: dict, stats: dict, x: jax.Array, actions: jax.Array, cfg: dict
) -> tuple[jax.Array, dict]:
    """割引率ごとの方策の行動 (B, G, action_dim) を、それぞれの割引率の価値で評価した値 (B, G) と、進めた
    価値ヘッドの状態。"""
    B, G = actions.shape[:2]
    values, stats = value_forward(
        p, stats, jnp.repeat(x, G, axis=0), actions.reshape(B * G, -1), cfg
    )
    return jnp.diagonal(values.reshape(B, G, G), axis1=1, axis2=2), stats


def critic_loss(
    p: dict,
    stats: dict,
    state: jax.Array,
    action: jax.Array,
    target: jax.Array,
    weights: jax.Array,
    cfg: dict,
):
    """重要度の重みを掛けた TD の損失、記録、優先度に使う TD 誤差 (B,)、進めた価値ヘッドの状態。

    ``num_bins`` が 1 なら二乗誤差。2 以上なら、割引率ごとの範囲で正規化した目標への HL-Gauss の交差
    エントロピーで、範囲は目標がはみ出した分だけ先に広げる。"""
    if cfg["value_detach_state"]:
        state = sg(state)
    logits, stats = value_logits(p, stats, state, action, cfg)
    if cfg["num_bins"] > 1:
        ranges = jnp.maximum(stats["ranges"], jnp.abs(target).max(0))
        stats = {**stats, "ranges": ranges}
        target_probs = hl_gauss_probs(target / ranges, cfg["num_bins"])
        per_gamma = -(target_probs * jax.nn.log_softmax(logits, -1)).sum(-1)
    else:
        ranges = stats["ranges"]
        per_gamma = (to_values(logits, ranges, cfg) - target) ** 2
    current = to_values(logits, ranges, cfg).mean(1)
    loss = jnp.mean(weights * per_gamma.mean(1))
    delta = target.mean(1) - current
    info = {
        "delta": delta.mean(),
        "critic_loss": loss,
        "curr_critic_value": current.mean(),
        "target_value": target.mean(),
        "value_range": ranges[-1],
        "td_error_abs": jnp.abs(delta).mean(),
        "is_weight_mean": weights.mean(),
    }
    return loss, info, sg(delta), stats


def value_report(logits: np.ndarray, ranges: np.ndarray, cfg: dict) -> dict[str, float]:
    """1 サンプルの出力 (num_gammas, num_bins) の記録。割引率で平均した値を ``value`` に、割引率が複数なら
    それぞれの値を、分布の critic なら割引率ごとの予測の分布の分散と範囲を足す。"""
    gammas = gamma_list(cfg["gamma"], cfg["multi_gammas"])
    multi = len(gammas) > 1
    num_bins = cfg["num_bins"]
    if num_bins > 1:
        support = np.linspace(-1.0, 1.0, num_bins + 1, dtype=np.float32)
        centers = (support[:-1] + support[1:]) / 2
        shifted = logits - logits.max(-1, keepdims=True)
        probs = np.exp(shifted) / np.exp(shifted).sum(-1, keepdims=True)
        mean = (probs * centers).sum(-1, keepdims=True)
        per_gamma = mean[:, 0] * ranges
        variance = (probs * (centers - mean) ** 2).sum(-1) * ranges**2
    else:
        per_gamma = logits[:, 0] * ranges
    report = {"value": float(per_gamma.mean())}
    if multi:
        report.update({f"value_g{g:.4f}": float(v) for g, v in zip(gammas, per_gamma, strict=True)})
    if num_bins > 1:
        for i, g in enumerate(gammas):
            suffix = f"_g{g:.4f}" if multi else ""
            report[f"value_variance{suffix}"] = float(variance[i])
            report[f"value_range{suffix}"] = float(ranges[i])
    return report


# ---------------------------------------------------------------- 次の状態の生成（MeanFlow）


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
    # 分散は進めた平均からのずれの 2 乗で進める（バッチの中の分散を使わないので、バッチが 1 でも進む）
    target_mean = lerp(target_mean, next_state.mean(0), MEANFLOW_EMA_RATE)
    target_var = lerp(target_var, jnp.mean((next_state - target_mean) ** 2, 0), MEANFLOW_EMA_RATE)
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


# ---------------------------------------------------------------- 状態の割引和の予測（TD-JEPA）

# 目標の予測器が予測器を指数移動平均で追う刻みと、内発報酬を標準化する誤差の統計の刻み
LATENT_TD_TARGET_EMA_RATE = 0.001
LATENT_TD_INTRINSIC_EMA_RATE = 0.01


def init_mlp(key: jax.Array, in_dim: int, hidden_dim: int, block_num: int, out_dim: int) -> dict:
    """prediction_head.py の ``_MLP``。"""
    keys = jax.random.split(key, block_num + 2)
    return {
        "fc_in": nn.init_linear(keys[0], in_dim, hidden_dim),
        "fc_mid": [nn.init_simba(k, hidden_dim, nn.init_linear) for k in keys[2:]],
        "fc_out": nn.init_linear(keys[1], hidden_dim, out_dim),
    }


def mlp(p: dict, x: jax.Array) -> jax.Array:
    x = nn.linear(p["fc_in"], x)
    for block in p["fc_mid"]:
        x = nn.simba(block, x)
    return nn.linear(p["fc_out"], nn.layer_norm(x, 1e-5))


def init_latent_td(key: jax.Array, state_dim: int, action_dim: int, cfg: dict) -> tuple[dict, dict]:
    """パラメータと、勾配では学習しない状態（目標の予測器と、誤差の指数移動平均の統計）。"""
    k_predictor, k_inverse = jax.random.split(key)
    hidden_dim, block_num = cfg["pred_hidden_dim"], cfg["pred_block_num"]
    predictor = init_mlp(
        k_predictor,
        state_dim + action_dim,
        hidden_dim,
        block_num,
        len(cfg["pred_gammas"]) * state_dim,
    )
    params = {
        "predictor": predictor,
        "inverse_dynamics": init_mlp(k_inverse, 2 * state_dim, hidden_dim, block_num, action_dim),
    }
    stats = {
        # 予測器と同じ値から始める。配列は別に持つ（学習の関数がパラメータと状態をその場で書き換えるため）
        "target_predictor": jax.tree.map(jnp.copy, predictor),
        "error_mean": jnp.zeros(()),
        "error_var": jnp.ones(()),
    }
    return params, stats


def latent_td_loss(
    p: dict,
    stats: dict,
    state: jax.Array,
    action: jax.Array,
    next_state: jax.Array,
    next_action: jax.Array,
    cfg: dict,
):
    """割引率ごとの将来の状態の割引和を TD で回帰する損失と逆運動モデルの損失、記録、遷移ごとの内発報酬
    (B,)、進めた状態。エピソードの終わりでもブートストラップする。"""
    if cfg["detach_predictor"]:
        state = sg(state)
    B, state_dim = state.shape
    pred_gammas = cfg["pred_gammas"]
    num_gammas = len(pred_gammas)
    gammas = jnp.asarray(pred_gammas, dtype=jnp.float32)[None, :, None]
    target_predictor = jax.tree.map(
        lambda target, online: lerp(target, online, LATENT_TD_TARGET_EMA_RATE),
        stats["target_predictor"],
        sg(p["predictor"]),
    )
    boot = mlp(target_predictor, jnp.concatenate([next_state, next_action], -1))
    boot = boot.reshape(B, num_gammas, state_dim)
    target = sg((1.0 - gammas) * next_state[:, None] + gammas * boot)
    pred = mlp(p["predictor"], jnp.concatenate([state, action], -1))
    pred = pred.reshape(B, num_gammas, state_dim)
    error_per_gamma = jnp.mean((pred - target) ** 2, -1)
    # 遷移ごとの誤差は割引率で平均したもの
    error = error_per_gamma.mean(-1)
    td_loss = error.mean()
    detached_error = sg(error)
    intrinsic = (
        cfg["intrinsic_reward_weight"]
        * (detached_error - stats["error_mean"])
        / jnp.sqrt(stats["error_var"] + 1e-8)
    )
    error_mean = lerp(stats["error_mean"], detached_error.mean(), LATENT_TD_INTRINSIC_EMA_RATE)
    error_var = lerp(
        stats["error_var"],
        jnp.mean((detached_error - error_mean) ** 2),
        LATENT_TD_INTRINSIC_EMA_RATE,
    )
    # 今の状態をそのまま予測にしたときの損失（td_loss の物差し）
    copy_loss = jnp.mean((sg(state)[:, None] - target) ** 2)
    # 行動は [-1, 1] なので tanh で範囲を合わせる
    idm_pred = jnp.tanh(mlp(p["inverse_dynamics"], jnp.concatenate([state, next_state], -1)))
    idm_loss = jnp.mean((idm_pred - action) ** 2)
    loss = cfg["td_loss_weight"] * td_loss + cfg["idm_loss_weight"] * idm_loss
    info = {
        "seq_loss": loss,
        "seq_td_loss": td_loss,
        "seq_idm_loss": idm_loss,
        "seq_td_copy_loss": copy_loss,
        **{
            f"seq_td_loss_g{gamma:g}": error_per_gamma[:, i].mean()
            for i, gamma in enumerate(pred_gammas)
        },
        "intrinsic_reward": intrinsic.mean(),
    }
    if B > 1:
        info.update(collapse_info(state, target.reshape(B, -1)))
    new_stats = {
        "target_predictor": target_predictor,
        "error_mean": error_mean,
        "error_var": error_var,
    }
    return loss, info, intrinsic, new_stats


# ---------------------------------------------------------------- 次の画像の潜在の生成（動画予測）
#
# π1 の動画予測の補助の損失（3.3 節）にならう。凍結した VAE（TAESD）で次のステップの画像を潜在にし、
# 状態のトークンと遷移の行動のトークンを読む Transformer が、その潜在を条件つきで生成する。生成は π1 の
# flow matching の代わりに MeanFlow にし（予測ヘッドの meanflow と同じ形）、区間の平均の速度 u で
# 1 ステップでもノイズから潜在まで進めるようにする。注意は非対称にし、ノイズを混ぜた潜在のトークンは状態と
# 行動のトークンを読むが、その逆は読まない。時刻 t はノイズの側に強く寄せて引き、ほぼきれいな画像を磨くの
# ではなく、観測と行動から場面の動きを予測させる。区間の終わり r は [0, t] から一様に引き、ノイズから
# きれいな潜在まで飛ぶ長い区間も学ばせる。勾配は状態を通ってエンコーダの学習する部分に届き、表現に密な
# 教師を与える。

VIDEO_EMA_RATE = 0.01


def video_tokens_num(cfg: dict) -> tuple[int, int]:
    """潜在のトークンの数と、トークンの幅（チャネル * パッチの面積）。"""
    num_images, channels, height, width = cfg["video_latent_shape"]
    patch = cfg["video_patch"]
    assert height % patch == 0 and width % patch == 0, (cfg["video_latent_shape"], patch)
    return num_images * (height // patch) * (width // patch), channels * patch * patch


def patchify(latent: jax.Array, patch: int) -> jax.Array:
    """潜在 (B, n, C, h, w) を、パッチごとのトークン (B, n * h/p * w/p, C * p * p) にする。"""
    B, n, C, h, w = latent.shape
    x = latent.reshape(B, n, C, h // patch, patch, w // patch, patch)
    x = x.transpose(0, 1, 3, 5, 2, 4, 6)
    return x.reshape(B, n * (h // patch) * (w // patch), C * patch * patch)


def unpatchify(tokens: jax.Array, latent_shape: tuple[int, ...], patch: int) -> jax.Array:
    """``patchify`` の逆。トークン (B, m, C * p * p) を潜在 (B, n, C, h, w) に戻す。"""
    n, C, h, w = latent_shape
    B = tokens.shape[0]
    x = tokens.reshape(B, n, h // patch, w // patch, C, patch, patch)
    x = x.transpose(0, 1, 4, 2, 5, 3, 6)
    return x.reshape(B, n, C, h, w)


def init_video(key: jax.Array, state_dim: int, action_dim: int, cfg: dict) -> tuple[dict, dict]:
    """パラメータと、標準化に使う指数移動平均の統計。"""
    token_dim, width = cfg["pred_token_dim"], cfg["pred_width"]
    state_tokens = state_dim // token_dim
    latent_tokens, patch_dim = video_tokens_num(cfg)
    keys = jax.random.split(key, 5 + cfg["pred_block_num"])
    params = {
        "state_in": nn.init_linear(keys[0], token_dim, width),
        "state_position": jnp.zeros((state_tokens, width)),
        "action_in": nn.init_linear(keys[1], action_dim, width),
        "latent_in": nn.init_linear(keys[2], patch_dim, width),
        "latent_position": jnp.zeros((latent_tokens, width)),
        # 時刻 t と区間の長さ t - r の特徴
        "time1": nn.init_linear(keys[3], 2 * width, width),
        "time2": nn.init_linear(keys[4], width, width),
        "blocks": [nn.init_timm_block(k, width) for k in keys[5:]],
        "norm": nn.init_layer_norm(width),
        "out_u": nn.init_zero_linear(width, patch_dim),
        "out_v": nn.init_zero_linear(width, patch_dim),
    }
    stats = {
        "latent_mean": jnp.zeros((latent_tokens, patch_dim)),
        "latent_var": jnp.ones((latent_tokens, patch_dim)),
        "error_mean": jnp.zeros(()),
        "error_var": jnp.ones(()),
    }
    return params, stats


def video_velocities(
    p: dict,
    state: jax.Array,
    action: jax.Array,
    noisy: jax.Array,
    t: jax.Array,
    r: jax.Array,
    cfg: dict,
) -> tuple[jax.Array, jax.Array]:
    """状態のトークン (B, n, token_dim)、遷移の行動 (B, A)、ノイズを混ぜた潜在のトークン (B, m, patch_dim)、
    時刻 t, r (B,) から、潜在のトークンの区間 [r, t] の平均の速度 u と、t での瞬間の速度 v
    （どちらも (B, m, patch_dim)）。"""
    width = cfg["pred_width"]
    n, m = state.shape[1], noisy.shape[1]
    time = jnp.concatenate([time_features(t, width), time_features(t - r, width)], -1)
    time = nn.linear(p["time2"], jax.nn.silu(nn.linear(p["time1"], time)))
    x = jnp.concatenate(
        [
            nn.linear(p["state_in"], state) + p["state_position"],
            nn.linear(p["action_in"], action)[:, None],
            nn.linear(p["latent_in"], noisy) + p["latent_position"] + time[:, None],
        ],
        1,
    )
    # 状態と行動のトークン（文脈）は文脈だけを読み、潜在のトークンはすべてを読む
    context = n + 1
    is_context = jnp.arange(context + m) < context
    mask = ~(is_context[:, None] & ~is_context[None, :])
    for block in p["blocks"]:
        x = nn.masked_timm_block(block, x, cfg["pred_heads"], mask)
    hidden = nn.affine_layer_norm(p["norm"], x[:, context:], 1e-5)
    return nn.linear(p["out_u"], hidden), nn.linear(p["out_v"], hidden)


def video_generate(
    p: dict, stats: dict, key: jax.Array, state: jax.Array, action: jax.Array, cfg: dict
) -> jax.Array:
    """状態 (B, state_dim) と遷移の行動 (B, A) から、次のステップの画像の潜在 (B, n, C, h, w) を生成する。
    純粋なノイズ（t = 1）から t = 0 までを ``video_sample_steps`` 個の等間隔の区間に分け、区間ごとに平均の
    速度で進めて、標準化を戻す。1 回なら学習の記録の seq_video_sample_error と同じ生成。"""
    B = state.shape[0]
    tokens = state.reshape(B, -1, cfg["pred_token_dim"])
    x = jax.random.normal(key, (B, *stats["latent_mean"].shape))
    steps = cfg["video_sample_steps"]
    for i in range(steps):
        t = jnp.full(B, 1.0 - i / steps)
        r = jnp.full(B, 1.0 - (i + 1) / steps)
        x = x - video_velocities(p, tokens, action, x, t, r, cfg)[0] / steps
    latent = x * jnp.sqrt(stats["latent_var"] + 1e-4) + stats["latent_mean"]
    return unpatchify(latent, cfg["video_latent_shape"], cfg["video_patch"])


def video_loss(
    p: dict,
    stats: dict,
    key: jax.Array,
    state: jax.Array,
    action: jax.Array,
    video: jax.Array,
    cfg: dict,
):
    """MeanFlow の損失、記録、遷移ごとの内発報酬 (B,)、進めた統計。``video`` は窓の画像の潜在
    (B, 2, n, C, h, w) で、1 番目（次のステップ）を生成の目標にする。0 番目（今のステップ）は、そのまま
    写したときの誤差（生成の誤差の物差し）を記録するのにだけ使う。"""
    B = state.shape[0]
    token_dim, patch = cfg["pred_token_dim"], cfg["video_patch"]
    video = sg(video.astype(jnp.float32))
    current, target = patchify(video[:, 0], patch), patchify(video[:, 1], patch)
    latent_mean = lerp(stats["latent_mean"], target.mean(0), VIDEO_EMA_RATE)
    latent_var = lerp(stats["latent_var"], jnp.mean((target - latent_mean) ** 2, 0), VIDEO_EMA_RATE)
    scale = jnp.sqrt(latent_var + 1e-4)
    target = (target - latent_mean) / scale
    current = (current - latent_mean) / scale

    k_time, k_interval, k_noise, k_start = jax.random.split(key, 4)
    t = jax.nn.sigmoid(jax.random.normal(k_time, (B,)) * cfg["time_sigma"] + cfg["time_mu"])
    r = t * jax.random.uniform(k_interval, (B,))
    noise = jax.random.normal(k_noise, target.shape)
    level = t[:, None, None]
    noisy = (1.0 - level) * target + level * noise
    velocity = noise - target
    tokens = state.reshape(B, -1, token_dim)
    # 予測ヘッドの meanflow と同じく、du/dt は流れに沿った微分を今の瞬間の速度 v の向きで取る
    frozen_tokens, frozen = sg(tokens), sg(p)
    _, v_now = video_velocities(frozen, frozen_tokens, action, noisy, t, r, cfg)
    _, dudt = jax.jvp(
        lambda z_, t_, r_: video_velocities(frozen, frozen_tokens, action, z_, t_, r_, cfg)[0],
        (noisy, t, r),
        (v_now, jnp.ones_like(t), jnp.zeros_like(r)),
    )
    u, v = video_velocities(p, tokens, action, noisy, t, r, cfg)
    mean_loss = adaptive_l2(u + (t - r)[:, None, None] * sg(dudt) - velocity, cfg["adaptive_c"])
    flow_loss = adaptive_l2(v - velocity, cfg["adaptive_c"])
    loss = cfg["pred_loss_weight"] * (mean_loss + flow_loss).mean()

    # 純粋なノイズから 1 ステップ（区間 [0, 1] の平均の速度）で生成した予測の誤差
    start = jax.random.normal(k_start, target.shape)
    ones, zeros = jnp.ones_like(t), jnp.zeros_like(t)
    generated = start - video_velocities(frozen, frozen_tokens, action, start, ones, zeros, cfg)[0]
    error = jnp.mean((generated - target) ** 2, (1, 2))
    copy_error = jnp.mean((current - target) ** 2, (1, 2))
    intrinsic = (
        cfg["intrinsic_reward_weight"]
        * (error - stats["error_mean"])
        / jnp.sqrt(stats["error_var"] + 1e-8)
    )
    error_mean = lerp(stats["error_mean"], error.mean(), VIDEO_EMA_RATE)
    error_var = lerp(stats["error_var"], jnp.mean((error - error_mean) ** 2), VIDEO_EMA_RATE)
    info = {
        "seq_loss": loss,
        "seq_video_mean_flow_loss": mean_loss.mean(),
        "seq_video_flow_loss": flow_loss.mean(),
        "seq_video_velocity_error": jnp.mean((sg(v) - velocity) ** 2),
        "seq_video_time": t.mean(),
        "seq_video_sample_error": error.mean(),
        "seq_video_copy_error": copy_error.mean(),
        "intrinsic_reward": intrinsic.mean(),
    }
    new_stats = {
        "latent_mean": latent_mean,
        "latent_var": latent_var,
        "error_mean": error_mean,
        "error_var": error_var,
    }
    return loss, info, sg(intrinsic), new_stats


# ---------------------------------------------------------------- 予測ヘッドの切り替え


def init_prediction(
    key: jax.Array, state_dim: int, action_dim: int, cfg: dict
) -> tuple[dict, dict]:
    if cfg["prediction_kind"] == "meanflow":
        return init_meanflow(key, state_dim, action_dim, cfg)
    elif cfg["prediction_kind"] == "latent_td":
        return init_latent_td(key, state_dim, action_dim, cfg)
    elif cfg["prediction_kind"] == "video":
        return init_video(key, state_dim, action_dim, cfg)
    else:
        assert False, cfg["prediction_kind"]


def prediction_loss(
    p: dict,
    stats: dict,
    key: jax.Array,
    state: jax.Array,
    action: jax.Array,
    next_state: jax.Array,
    next_action: jax.Array,
    video: jax.Array,
    cfg: dict,
):
    """予測ヘッドの損失、記録、遷移ごとの内発報酬 (B,)、進めた状態。``video`` は窓の画像の潜在
    (B, 2, ...) で、予測ヘッドが video のときだけ読む（ほかでは幅 0 の配列）。"""
    if cfg["prediction_kind"] == "meanflow":
        return meanflow_loss(p, stats, key, state, action, next_state, cfg)
    elif cfg["prediction_kind"] == "latent_td":
        return latent_td_loss(p, stats, state, action, next_state, next_action, cfg)
    elif cfg["prediction_kind"] == "video":
        return video_loss(p, stats, key, state, action, video, cfg)
    else:
        assert False, cfg["prediction_kind"]
