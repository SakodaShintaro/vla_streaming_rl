# SPDX-License-Identifier: MIT
"""リプレイから学ぶ VLA のネットワーク。

``VLMReader`` が観測を読んで作った画像のトークンの表現を、学習する射影とトークンを混ぜる層が状態にして、
方策・行動価値・予測のヘッドが読む。学習（リプレイの窓と、``streaming_update`` なら最新の窓）と推論は、
それぞれ 1 つの jit した関数にしてある。``streaming_update`` の LoRA の勾配は、前のティックの読みについて取る。
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import DictConfig

from vla_streaming_rl.jax_vla import heads, nn
from vla_streaming_rl.jax_vla.vlm_reader import VLMReader, init_encoder, lora_image, to_state

sg = jax.lax.stop_gradient

POLICY_KINDS = ("meanflow", "tanh")
VALUE_KINDS = ("mlp", "hyperspherical")
PREDICTION_KINDS = ("meanflow", "latent_td")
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


def head_terms(
    params: dict,
    stats: dict,
    key: jax.Array,
    features: jax.Array,
    state: jax.Array,
    prediction_state: jax.Array,
    next_state: jax.Array,
    action: jax.Array,
    reward: jax.Array,
    done: jax.Array,
    weights: jax.Array,
    cfg: dict,
):
    """現在の状態（勾配あり）と次の状態、遷移の行動、報酬と終端 (B, 1)、重要度の重み
    (B,) からヘッドの損失。損失、記録、TD 誤差 (B,)、進めたヘッドの状態を返す。
    ``prediction_state`` は予測ヘッドが読む現在の状態（値は ``state`` と同じ）。"""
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


class OffPolicyNetwork(VLMReader):
    """パラメータ・ヘッドの統計と、jit した学習・推論の関数を持つ。観測の読みは ``VLMReader``。"""

    def __init__(
        self,
        *,
        image_shapes: list[tuple[int, ...]],
        action_dim: int,
        args: DictConfig,
        seed: int,
    ) -> None:
        self.cfg = head_config(args, action_dim)
        cfg = self.cfg
        self.key = jax.random.PRNGKey(seed)
        k_enc, k_policy, k_value, k_pred, k_lora, self.key = jax.random.split(self.key, 6)
        super().__init__(
            image_shapes=image_shapes, action_dim=action_dim, args=args, lora_key=k_lora
        )
        policy, policy_stats = heads.init_policy(k_policy, self.state_dim, action_dim, cfg)
        value, value_stats = heads.init_value(k_value, self.state_dim, action_dim, cfg)
        prediction, prediction_stats = heads.init_prediction(
            k_pred, self.state_dim, action_dim, cfg
        )
        self.params = {
            "encoder": init_encoder(k_enc, self.hidden_size, self.tokens_num, cfg),
            "policy": policy,
            "value": value,
            "prediction": prediction,
        }
        # 勾配では学習しないが学習中に変わる、ヘッドの状態
        self.stats = {"policy": policy_stats, "value": value_stats, "prediction": prediction_stats}

        self._infer = jax.jit(lambda *inputs: self._infer_impl(cfg, *inputs))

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
            prediction_state = state
            action = batch["actions"][:, 1]
            reward = batch["rewards"][:, 1]
            done = batch["dones"][:, 1]
            weights = batch["weights"]
            if streaming is not None:
                # 前のティックの表現を LoRA まで勾配が届くように読み直し、最新の窓を 1 サンプル足す。
                # 予測ヘッドの損失の勾配は LoRA に流さない（予測しやすい表現に寄って状態の尺度が膨らむ）
                image = lora_image(const, train["lora"], lora_scale, streaming["inputs"])
                stream_obs = jnp.stack([image, streaming["next_obs"].astype(jnp.float32)])[None]
                stream_state, stream_next_state = window_states(
                    enc,
                    stream_obs,
                    streaming["actions"][None],
                    streaming["rewards"][None],
                    streaming["scalar_obs"][None],
                )
                state = jnp.concatenate([state, stream_state])
                prediction_state = jnp.concatenate([prediction_state, sg(stream_state)])
                next_state = jnp.concatenate([next_state, stream_next_state])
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
