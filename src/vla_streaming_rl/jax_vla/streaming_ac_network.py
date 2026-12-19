# SPDX-License-Identifier: MIT
"""最新の遷移 1 つだけから学ぶ VLA のネットワーク（Stream-X の Stream AC(λ)）。

``VLMReader`` が観測を読んで作った画像のトークンの表現を、座標ごとの通算の平均と分散で正規化し、学習する射影と
トークンを混ぜる層が状態にして、ガウス分布の方策・状態価値・予測のヘッドが読む。エンコーダは状態価値の
ネットワークの一部として学び、方策はその状態を勾配を流さずに読む。状態価値と方策はどちらも TD 誤差と適格度トレースで ``nn.streaming_update`` により更新する。LoRA があれば状態価値の
ネットワークの一部として学ぶ。リプレイは持たない。
"""

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig

from vla_streaming_rl.jax_vla import heads, nn, pose
from vla_streaming_rl.jax_vla.head_config import prediction_config, value_config
from vla_streaming_rl.jax_vla.vlm_reader import VLMReader, init_encoder, lora_image, to_state

sg = jax.lax.stop_gradient

# パラメータの分け方。状態価値のネットワーク（エンコーダと価値ヘッド。LoRA があれば LoRA も）と方策ヘッド
# は、どちらも TD 誤差と適格度トレースで更新する。予測ヘッドは最新の遷移の損失の勾配で更新する
CRITIC_KEYS = ("encoder", "value")
ACTOR_KEYS = ("policy",)
# 状態価値のヘッドに渡す、幅が 0 の行動
NO_ACTION = jnp.zeros((1, 0))


def head_config(args: DictConfig, action_dim: int) -> dict:
    """config の policy_head / value_head / prediction_head と vla から、ヘッドの計算が使う値を集めたもの。"""
    assert args.policy_head.kind == "gaussian", args.policy_head.kind
    # 適格度トレースが運ぶ TD 誤差は 1 つなので、割引率は 1 つだけ
    assert list(args.multi_gammas) == [], args.multi_gammas
    return {
        "action_dim": action_dim,
        "token_dim": args.vla.token_dim,
        "gamma": float(args.gamma),
        "multi_gammas": [float(g) for g in args.multi_gammas],
        "actor_lr": float(args.actor_lr),
        "critic_lr": float(args.critic_lr),
        "trace_lambda": float(args.trace_lambda),
        "optimizer_retention": float(args.optimizer_retention),
        "policy_hidden_dim": args.policy_head.hidden_dim,
        "policy_block_num": args.policy_head.block_num,
        "entropy_coefficient": float(args.policy_head.entropy_coefficient),
        **value_config(args.value_head),
        **prediction_config(args.prediction_head, args.vla.token_dim),
        "mixer_layers": args.vla.token_mixer_layers,
        "mixer_heads": args.vla.token_mixer_heads,
        "mixer_layer_scale_init": float(args.vla.token_mixer_layer_scale_init),
        **pose.pose_config(args),
        # 学習モードか（入力の正規化の統計を、読むたびに進めるか）
        "training": True,
    }


class StreamingACNetwork(VLMReader):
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
        k_enc, k_policy, k_value, k_pred, k_lora, k_sparse, self.key = jax.random.split(self.key, 7)
        super().__init__(
            image_shapes=image_shapes, action_dim=action_dim, args=args, lora_key=k_lora
        )
        policy = heads.init_gaussian_policy(k_policy, self.state_dim, action_dim, cfg)
        # 状態価値は、行動の幅が 0 の行動価値のヘッド
        value, value_stats = heads.init_value(k_value, self.state_dim, 0, cfg)
        prediction, prediction_stats = heads.init_prediction(
            k_pred, self.state_dim, action_dim, cfg
        )
        self.params = {
            "encoder": init_encoder(k_enc, self.hidden_size, self.tokens_num, cfg),
            **heads.erk_sparse_init(
                k_sparse, {"policy": policy, "value": value}, args.erk_sparsity
            ),
            "prediction": prediction,
        }
        if cfg["pose_aux"]:
            # 補助ヘッドがないときに乱数の流れを変えないように、使うときだけ鍵を分ける
            k_pose, self.key = jax.random.split(self.key)
            self.params["pose"] = pose.init_pose_head(
                k_pose, self.state_dim, args.pose_aux_hidden_dim
            )
        # 勾配では学習しないが学習中に変わる、ヘッドの状態と、VLM の出す表現の通算の平均と分散
        self.stats = {
            "value": value_stats,
            "prediction": prediction_stats,
            "obs": nn.init_running_stats((self.num_positions, self.hidden_size)),
        }

        self._infer = jax.jit(lambda *inputs: self._infer_impl(cfg, *inputs))
        self._update_obs_stats = jax.jit(nn.update_running_stats)

    def represent(
        self,
        images: list[np.ndarray],
        scalar_obs: np.ndarray,
        prev_action: np.ndarray,
        reward: float,
        instruction: str,
        reset_state: bool,
    ) -> jax.Array:
        """観測を流れに積み、画像のトークンの表現 (num_positions, hidden_size) を返す。表現の通算の統計も進める。"""
        image = super().represent(images, scalar_obs, prev_action, reward, instruction, reset_state)
        self.stats["obs"] = self._update_obs_stats(self.stats["obs"], image.astype(jnp.float32))
        return image

    # ------------------------------------------------------------ 推論

    def _infer_impl(self, cfg, params, stats, key, image, action, reward, scalar_obs):
        state = to_state(
            params["encoder"],
            self.frequencies,
            nn.normalize_by_running_stats(stats["obs"], image.astype(jnp.float32))[None],
            action[None],
            reward[None],
            scalar_obs[None],
            cfg,
        )
        action = heads.gaussian_sample(params["policy"], key, state)
        logits, value_stats = heads.value_logits(
            params["value"], stats["value"], state, NO_ACTION, cfg
        )
        return action[0], logits[0], state[0], value_stats

    def infer(
        self,
        image: jax.Array,
        action: np.ndarray,
        reward: np.ndarray,
        scalar_obs: np.ndarray,
    ) -> tuple[np.ndarray, dict, jax.Array]:
        """最新のステップの表現と前の行動・報酬（スケールしたもの）・スカラーの観測から、方策のサンプル (A,)（行動の
        範囲に切り詰める前）、価値の記録、ヘッドが読んだ状態。価値ヘッドが入力の正規化の統計を持つなら、学習モードではここでも進む。"""
        self.key, key = jax.random.split(self.key)
        action, logits, state, self.stats["value"] = self._infer(
            self.params,
            self.stats,
            key,
            image,
            jnp.asarray(action, dtype=jnp.float32),
            jnp.asarray(reward, dtype=jnp.float32),
            jnp.asarray(scalar_obs, dtype=jnp.float32),
        )
        action, logits, ranges = jax.device_get((action, logits, self.stats["value"]["ranges"]))
        return action, heads.value_report(logits, ranges, self.cfg), state

    # ------------------------------------------------------------ 学習

    def init_optimizer(self) -> dict:
        critic = {k: self.params[k] for k in CRITIC_KEYS}
        if self.use_lora_gdn:
            critic["lora"] = self.lora
        opt_state = {
            "critic": nn.init_streaming_optimizer(critic),
            "actor": nn.init_streaming_optimizer({k: self.params[k] for k in ACTOR_KEYS}),
            "prediction": nn.init_streaming_optimizer(self.params["prediction"]),
        }
        if self.cfg["pose_aux"]:
            opt_state["pose"] = pose.init_pose_optimizer(self.params)
        return opt_state

    def make_learn(self):
        """jit した学習の 1 回の更新（Stream AC(λ)）。``transition`` は前のティックと今のティックの 2 行（表現
        ``obs`` (2, P, hidden)、その観測の前に選んだ行動 ``actions`` (2, A)、その観測と一緒に受けた報酬
        ``rewards`` (2, 1)、``scalar_obs`` (2, SCALAR_OBS_DIM)）と、今のティックの終端 ``done``、エピソードの
        終わり ``episode_end``、今の観測で選んで次に実行する行動 ``next_action`` (A,)。``samples`` (2, A) は
        ``actions`` の行動を選んだときの、範囲に切り詰める前の方策のサンプル。"""
        cfg = self.cfg
        frequencies = self.frequencies
        lora_scale = self.lora_scale
        use_lora_gdn = self.use_lora_gdn

        def state_of(enc, stats, image, transition, row):
            return to_state(
                enc,
                frequencies,
                nn.normalize_by_running_stats(stats["obs"], image.astype(jnp.float32))[None],
                transition["actions"][None, row],
                transition["rewards"][None, row],
                transition["scalar_obs"][None, row],
                cfg,
            )

        def learn(params, lora, opt_state, stats, key, transition, lora_inputs, const):
            action = transition["actions"][None, 1]
            next_action = transition["next_action"][None]
            critic = {k: params[k] for k in CRITIC_KEYS}
            if use_lora_gdn:
                # LoRA の勾配は 1 回前の重みで取り、今の重みを更新する
                critic["lora"] = lora_inputs["lora"]

            def value_fn(critic):
                if use_lora_gdn:
                    image = lora_image(const, critic["lora"], lora_scale, lora_inputs)
                else:
                    image = transition["obs"][0]
                state = state_of(critic["encoder"], stats, image, transition, 0)
                value_state = sg(state) if cfg["value_detach_state"] else state
                value, value_stats = heads.value_forward(
                    critic["value"], stats["value"], value_state, NO_ACTION, cfg
                )
                return value[0, 0], (state, sg(image), value_stats)

            (value, (state, image, value_stats)), value_grads = jax.value_and_grad(
                value_fn, has_aux=True
            )(critic)
            state = sg(state)
            next_state = sg(state_of(params["encoder"], stats, transition["obs"][1], transition, 1))
            next_value, value_stats = heads.value_forward(
                params["value"], value_stats, next_state, NO_ACTION, cfg
            )

            def prediction_fn(prediction):
                loss, info, intrinsic, prediction_stats = heads.prediction_loss(
                    prediction,
                    stats["prediction"],
                    key,
                    state,
                    action,
                    next_state,
                    next_action,
                    cfg,
                )
                return loss, (info, intrinsic, prediction_stats)

            prediction_grads, (prediction_info, intrinsic, prediction_stats) = jax.grad(
                prediction_fn, has_aux=True
            )(params["prediction"])
            # 内発報酬は遷移の報酬に足す。TD の目標にだけ入り、観測の文には入らない
            reward = transition["rewards"][1, 0] + sg(intrinsic)[0]
            target = reward + (1 - transition["done"]) * cfg["gamma"] * next_value[0, 0]
            delta = sg(target - value)

            def log_prob_fn(actor):
                """実行した行動の対数密度と、TD 誤差の符号をかけたエントロピーの項（トレースに TD 誤差がかかると、
                エントロピーを増やす向きになる）。"""
                log_prob, entropy, info = heads.gaussian_log_prob(
                    actor["policy"], state, transition["samples"][None, 1]
                )
                return (log_prob + cfg["entropy_coefficient"] * jnp.sign(delta) * entropy)[0], info

            actor = {k: params[k] for k in ACTOR_KEYS}
            log_prob_grads, policy_info = jax.grad(log_prob_fn, has_aux=True)(actor)

            pose_info = {}
            if cfg["pose_aux"]:
                # 前のティックの観測の状態から、そのときの相対姿勢を回帰する
                pose_grads, pose_info = pose.pose_grads(
                    params,
                    lambda encoder: state_of(encoder, stats, image, transition, 0),
                    transition["pose"][0],
                    cfg,
                )

            trace_decay = cfg["gamma"] * cfg["trace_lambda"]
            actor, actor_opt = nn.streaming_update(
                actor,
                log_prob_grads,
                opt_state["actor"],
                delta,
                cfg["actor_lr"],
                trace_decay,
                cfg["optimizer_retention"],
                transition["episode_end"],
            )
            trained = {k: params[k] for k in CRITIC_KEYS}
            if use_lora_gdn:
                trained["lora"] = lora
            trained, critic_opt = nn.streaming_update(
                trained,
                value_grads,
                opt_state["critic"],
                delta,
                cfg["critic_lr"],
                trace_decay,
                cfg["optimizer_retention"],
                transition["episode_end"],
            )
            if use_lora_gdn:
                lora = trained["lora"]
            prediction, prediction_opt = nn.streaming_update(
                params["prediction"],
                jax.tree.map(jnp.negative, prediction_grads),
                opt_state["prediction"],
                1.0,
                cfg["actor_lr"],
                0.0,
                cfg["optimizer_retention"],
                True,
            )
            # 補助ヘッドは TD では更新しないので、params の値から始める
            new_params = {
                **params,
                **actor,
                **{k: trained[k] for k in CRITIC_KEYS},
                "prediction": prediction,
            }
            new_opt_state = {"critic": critic_opt, "actor": actor_opt, "prediction": prediction_opt}
            # 補助損失の勾配（更新前の重みで取ったもの）を、TD で更新した後の重みに足す
            if cfg["pose_aux"]:
                new_params, new_opt_state["pose"] = pose.apply_pose_grads(
                    new_params, pose_grads, opt_state["pose"], cfg
                )
            new_stats = {"value": value_stats, "prediction": prediction_stats, "obs": stats["obs"]}
            info = {
                **policy_info,
                **prediction_info,
                **pose_info,
                "delta": delta,
                "td_error_abs": jnp.abs(delta),
                "curr_critic_value": value,
                "target_value": target,
                "trace_norm": nn.global_norm(critic_opt["trace"]),
                "actor_trace_norm": nn.global_norm(actor_opt["trace"]),
            }
            info = {f"losses/{k}": v for k, v in info.items()}
            return new_params, lora, new_opt_state, sg(new_stats), info

        # パラメータと最適化器の状態と統計はその場で書き換える。LoRA は前のティックの読みが同じ配列を
        # 持っていることがあるので donate しない
        return jax.jit(learn, donate_argnums=(0, 2, 3))

    def parameter_count(self) -> int:
        return sum(x.size for x in jax.tree.leaves((self.params, self.lora)))

    def eval(self) -> None:
        """評価モードにする。推論で、価値ヘッドの入力の正規化の統計を進めなくなる。"""
        cfg = {**self.cfg, "training": False}
        self._infer = jax.jit(lambda *inputs: self._infer_impl(cfg, *inputs))
