# SPDX-License-Identifier: MIT
"""連続するティックの区間ごとに、言語モデルまで逆伝播して学ぶ actor-critic のネットワーク。

行動するときは ``VLMReader`` が 1 ティックずつ流れを読む。学習するときは、区間のトークンを区間の始めの状態から
``qwen.segment_forward`` でまとめて読み直すので、区間の中のティックをまたぐ勾配が、GDN の再帰と attention の
両方を通って流れる（区間の長さで打ち切った BPTT）。区間より前へは流れない。

損失は、λ-return への状態価値の回帰、方策勾配とエントロピー、次のティックの画像の特徴の予測。予測の目標は凍結した
ビジョンタワーの出力なので、学習しても動かない。方策は状態を勾配を流さずに読む。ビジョンタワーと語の埋め込みは学習しない。
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import DictConfig

from vla_streaming_rl.jax_vla import heads, nn, qwen
from vla_streaming_rl.jax_vla.head_config import value_config
from vla_streaming_rl.jax_vla.vlm_reader import VLMReader, init_encoder, to_state

sg = jax.lax.stop_gradient

LM_TRAIN_KINDS = ("full", "lora")


def head_config(args: DictConfig, action_dim: int) -> dict:
    """config から、計算が使う値を集めたもの。"""
    assert args.policy_head.kind == "gaussian", args.policy_head.kind
    assert args.lm_train in LM_TRAIN_KINDS, args.lm_train
    assert list(args.multi_gammas) == [], args.multi_gammas
    return {
        "action_dim": action_dim,
        "token_dim": args.vla.token_dim,
        "gamma": float(args.gamma),
        "multi_gammas": [],
        "return_lambda": float(args.return_lambda),
        "critic_loss_weight": float(args.critic_loss_weight),
        "prediction_loss_weight": float(args.prediction_loss_weight),
        "prediction_heads": args.prediction_heads,
        "policy_hidden_dim": args.policy_head.hidden_dim,
        "policy_block_num": args.policy_head.block_num,
        "entropy_coefficient": float(args.policy_head.entropy_coefficient),
        **value_config(args.value_head),
        "mixer_layers": args.vla.token_mixer_layers,
        "mixer_heads": args.vla.token_mixer_heads,
        "mixer_layer_scale_init": float(args.vla.token_mixer_layer_scale_init),
        # 学習モードか（入力の正規化の統計を、読むたびに進めるか）
        "training": True,
    }


def lambda_returns(
    values: jax.Array,
    bootstrap: jax.Array,
    rewards: jax.Array,
    done: jax.Array,
    episode_end: jax.Array,
    gamma: float,
    lam: float,
) -> jax.Array:
    """区間の各ティックの λ-return (T,)。``values`` (T,) は各ティックの状態価値、``bootstrap`` は区間の次の
    ティックの状態価値。``rewards``, ``done``, ``episode_end`` (T,) は、そのティックの行動の結果のもの。

    エピソードの終わりの観測のティックは、次がリセットの観測で行動の結果ではない（学習に使わない）ので、
    その手前のティックで λ の再帰を切り、終わりの観測の価値だけを使う（``done`` ならそれも使わない）。"""
    next_values = jnp.concatenate([values[1:], bootstrap[None]])

    def step(next_return, inputs):
        reward, next_value, is_done, is_end = inputs
        carried = jnp.where(is_end, next_value, (1 - lam) * next_value + lam * next_return)
        result = reward + gamma * (1 - is_done) * carried
        return result, result

    _, returns = jax.lax.scan(
        step, bootstrap, (rewards, next_values, done, episode_end), reverse=True
    )
    return returns


def init_predictor(
    key: jax.Array, args: DictConfig, action_dim: int, tokens_num: int, hidden_size: int
) -> dict:
    keys = jax.random.split(key, 2 + args.prediction_block_num)
    width = args.prediction_width
    return {
        "state_in": nn.init_linear(keys[0], args.vla.token_dim, width),
        "action_in": nn.init_linear(keys[1], action_dim, width),
        "position": jnp.zeros((tokens_num, width)),
        "blocks": [nn.init_timm_block(k, width) for k in keys[2:]],
        "norm": nn.init_layer_norm(width),
        # 0 から始めて、初めは目標の平均を予測する
        "out": nn.init_zero_linear(width, hidden_size),
    }


def predict_image(
    p: dict, state: jax.Array, action: jax.Array, num_positions: int, cfg: dict
) -> jax.Array:
    """状態 (B, state_dim) とそこで選んだ行動 (B, A) から、次の画像のトークンの特徴 (B, P, hidden)。"""
    tokens = nn.linear(p["state_in"], state.reshape(state.shape[0], -1, cfg["token_dim"]))
    x = tokens + p["position"] + nn.linear(p["action_in"], action)[:, None]
    for block in p["blocks"]:
        x = nn.timm_block(block, x, cfg["prediction_heads"])
    # 状態のトークンは、画像のトークンが先頭に並ぶ
    return nn.linear(p["out"], nn.affine_layer_norm(p["norm"], x[:, :num_positions], 1e-6))


class SegmentACNetwork(VLMReader):
    """パラメータ・統計と、jit した学習・推論の関数を持つ。

    ``params["lm"]`` は言語モデルの学習する部分（fp32）。行動のときに読む重みは、``sync_reader`` が
    そこから作って ``self.encoder`` に置く。"""

    def __init__(
        self,
        *,
        image_shapes: list[tuple[int, ...]],
        action_dim: int,
        args: DictConfig,
        seed: int,
    ) -> None:
        # 上の数層だけの LoRA（vla.use_lora_gdn）とは別の仕組みで学ぶ。ヘッドが読むのは 1 層だけ
        assert not args.vla.use_lora_gdn
        assert args.vla.image_layer_stop == args.vla.image_layer_start + 1
        self.cfg = head_config(args, action_dim)
        cfg = self.cfg
        self.training = True
        self.key = jax.random.PRNGKey(seed)
        k_enc, k_policy, k_value, k_pred, k_lm, k_unused, self.key = jax.random.split(self.key, 7)
        super().__init__(
            image_shapes=image_shapes, action_dim=action_dim, args=args, lora_key=k_unused
        )
        value, value_stats = heads.init_value(k_value, self.state_dim, 0, cfg)

        base = self.encoder.weights["text"]["layers"]
        if args.lm_train == "full":
            # 計算は元の dtype で、更新の積算は fp32 でする
            dtypes = jax.tree.map(lambda w: w.dtype, base)
            lm = jax.tree.map(lambda w: jnp.array(w, dtype=jnp.float32, copy=True), base)
            self.lm_base = None

            def lm_layers(lm, lm_base):
                del lm_base
                return jax.tree.map(lambda w, dtype: w.astype(dtype), lm, dtypes)

        elif args.lm_train == "lora":
            rank, scale = args.vla.gdn_lora_rank, args.vla.gdn_lora_alpha / args.vla.gdn_lora_rank
            lm = [
                self._init_lora(k, d, rank)
                for k, d in zip(jax.random.split(k_lm, len(base)), base, strict=True)
            ]
            self.lm_base = base

            def lm_layers(lm, lm_base):
                return [
                    {
                        name: qwen.LoraWeight(w, p[name]["A"], p[name]["B"], jnp.float32(scale))
                        if name in p
                        else w
                        for name, w in d.items()
                    }
                    for p, d in zip(lm, lm_base, strict=True)
                ]

        else:
            assert False, args.lm_train
        self._lm_layers = lm_layers

        self.params = {
            "lm": lm,
            "encoder": init_encoder(k_enc, self.hidden_size, self.tokens_num, cfg),
            "policy": heads.init_gaussian_policy(k_policy, self.state_dim, action_dim, cfg),
            "value": value,
            "prediction": init_predictor(
                k_pred, args, action_dim, self.tokens_num, self.hidden_size
            ),
        }
        # 勾配では学習しないが学習中に変わる、価値ヘッドの状態と、言語モデルの出す表現・ビジョンタワーの出す
        # 特徴の通算の平均と分散
        shape = (self.num_positions, self.hidden_size)
        self.stats = {
            "value": value_stats,
            "obs": nn.init_running_stats(shape),
            "vision": nn.init_running_stats(shape),
        }
        self.lm_opt = optax.chain(
            optax.clip_by_global_norm(args.max_grad_norm), optax.adam(args.lm_lr)
        )
        self.max_grad_norm = float(args.max_grad_norm)
        self.head_opt = optax.adamw(args.head_lr, weight_decay=args.weight_decay)
        self._reader_layers = jax.jit(lm_layers)
        self._infer = jax.jit(lambda *inputs: self._infer_impl(cfg, *inputs))
        self._update_stats = jax.jit(nn.update_running_stats)
        self.sync_reader()

    @staticmethod
    def _init_lora(key: jax.Array, layer: dict, rank: int) -> dict:
        """層の線形写像すべての LoRA。A は一様乱数、B は 0 で始め、学習の始めは元の重みと同じ。"""
        # conv は畳み込みの重み (C, 幅) で、線形写像ではない
        names = [name for name, w in layer.items() if w.ndim == 2 and name != "conv"]
        return {
            name: {
                "A": nn.uniform(k, (rank, layer[name].shape[1]), layer[name].shape[1] ** -0.5),
                "B": jnp.zeros((layer[name].shape[0], rank)),
            }
            for name, k in zip(names, jax.random.split(key, len(names)), strict=True)
        }

    def sync_reader(self) -> None:
        """行動のときに読む言語モデルの重みを、``params["lm"]`` から作り直す。"""
        text = self.encoder.weights["text"]
        text["layers"] = self._reader_layers(self.params["lm"], self.lm_base)

    def represent(
        self,
        images: list[np.ndarray],
        scalar_obs: np.ndarray,
        prev_action: np.ndarray,
        reward: float,
        instruction: str,
        reset_state: bool,
    ) -> jax.Array:
        """観測を流れに積み、画像のトークンの表現 (num_positions, hidden_size) を返す。学習モードなら、表現と
        ビジョンタワーの特徴の通算の統計も進める。"""
        image = super().represent(images, scalar_obs, prev_action, reward, instruction, reset_state)
        if self.training:
            vision = self.encoder.latest_step["image_tokens"]
            for name, x in (("obs", image), ("vision", vision)):
                self.stats[name] = self._update_stats(self.stats[name], x.astype(jnp.float32))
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
            params["value"], stats["value"], state, jnp.zeros((1, 0)), cfg
        )
        value = heads.to_values(logits, value_stats["ranges"], cfg)
        return action[0], logits[0], value[0, 0], state[0], value_stats

    def infer(
        self, image: jax.Array, action: np.ndarray, reward: np.ndarray, scalar_obs: np.ndarray
    ) -> tuple[np.ndarray, float, dict, jax.Array]:
        """最新のティックの表現と前の行動・報酬（スケールしたもの）・スカラーの観測から、方策のサンプル (A,)
        （行動の範囲に切り詰める前）、状態価値、価値の記録、ヘッドが読んだ状態。"""
        self.key, key = jax.random.split(self.key)
        # 言語モデルの重みは使わないので渡さない
        params = {name: self.params[name] for name in ("encoder", "policy", "value")}
        action, logits, value, state, self.stats["value"] = self._infer(
            params,
            self.stats,
            key,
            image,
            jnp.asarray(action, dtype=jnp.float32),
            jnp.asarray(reward, dtype=jnp.float32),
            jnp.asarray(scalar_obs, dtype=jnp.float32),
        )
        action, logits, value, ranges = jax.device_get(
            (action, logits, value, self.stats["value"]["ranges"])
        )
        return action, float(value), heads.value_report(logits, ranges, self.cfg), state

    # ------------------------------------------------------------ 学習

    def init_optimizer(self) -> dict:
        return {
            "lm": self.lm_opt.init(self.params["lm"]),
            "heads": self.head_opt.init({k: v for k, v in self.params.items() if k != "lm"}),
        }

    def learn_const(self) -> dict:
        """学習の関数に渡す、学習しない重み。"""
        return {"embed": self.encoder.weights["text"]["embed"], "lm_base": self.lm_base}

    def make_learn(self):
        """jit した、区間 1 つでの 1 回の更新。

        ``batch`` は区間の T ティックの、そのティックの前の行動 ``prev_actions`` (T, A) と報酬 ``prev_rewards``
        (T, 1)、``scalar_obs``、方策のサンプル ``samples`` (T, A)、実行した行動 ``actions`` (T, A)、その結果の
        報酬 ``rewards``・終端 ``done``・エピソードの終わり ``episode_end`` (T,)、結果のあるティックか
        ``valid`` (T,)、次のティックのビジョンタワーの特徴 ``next_vision`` (T, P, hidden)、区間の次のティックの
        状態価値 ``bootstrap``。``segment`` と ``start_state`` は ``qwen.segment_forward`` の入力。"""
        cfg = self.cfg
        frequencies = self.frequencies
        text_config = self.encoder.text_config
        num_positions = self.num_positions
        lm_layers, lm_opt, head_opt = self._lm_layers, self.lm_opt, self.head_opt
        max_grad_norm = self.max_grad_norm
        no_action = jnp.zeros((1, 0))

        def loss_fn(params, stats, const, start_state, segment, batch):
            valid = batch["valid"]
            count = jnp.maximum(valid.sum(), 1.0)

            def mean(x):
                return (x * valid).sum() / count

            image = qwen.segment_forward(
                const["embed"],
                lm_layers(params["lm"], const["lm_base"]),
                start_state,
                segment,
                text_config,
            ).reshape(valid.shape[0], num_positions, -1)
            state = to_state(
                params["encoder"],
                frequencies,
                nn.normalize_by_running_stats(stats["obs"], image),
                batch["prev_actions"],
                batch["prev_rewards"],
                batch["scalar_obs"],
                cfg,
            )
            no_actions = jnp.repeat(no_action, valid.shape[0], axis=0)
            # 目標を作る読みでは、価値ヘッドの統計を進めない
            values, _ = heads.value_forward(
                sg(params["value"]),
                stats["value"],
                sg(state),
                no_actions,
                {**cfg, "training": False},
            )
            returns = lambda_returns(
                values[:, 0],
                batch["bootstrap"],
                batch["rewards"],
                batch["done"],
                batch["episode_end"],
                cfg["gamma"],
                cfg["return_lambda"],
            )
            # critic_loss は全体の平均を取るので、使うティックの平均になる重みを渡す
            critic_loss, critic_info, _, value_stats = heads.critic_loss(
                params["value"],
                stats["value"],
                state,
                no_actions,
                returns[:, None],
                valid * valid.shape[0] / count,
                cfg,
            )
            advantage = sg(returns - values[:, 0])
            log_prob, entropy, policy_info = heads.gaussian_log_prob(
                params["policy"],
                sg(state),
                batch["samples"],
            )
            # エントロピーの項は、Stream AC(λ) と同じく advantage の大きさに比例させる。定数にすると、
            # advantage が小さい区間でエントロピーだけが効き、標準偏差が行動の範囲を超えて広がる
            entropy_bonus = cfg["entropy_coefficient"] * jnp.abs(advantage) * entropy
            policy_loss = -mean(log_prob * advantage + entropy_bonus)

            target = nn.normalize_by_running_stats(stats["vision"], batch["next_vision"])
            current = nn.normalize_by_running_stats(
                stats["vision"],
                segment["image_tokens"].astype(jnp.float32).reshape(target.shape),
            )
            predicted = predict_image(
                params["prediction"], state, batch["actions"], num_positions, cfg
            )
            prediction_loss = mean(jnp.mean((predicted - target) ** 2, (1, 2)))
            loss = (
                cfg["critic_loss_weight"] * critic_loss
                + policy_loss
                + cfg["prediction_loss_weight"] * prediction_loss
            )
            info = {
                **critic_info,
                **policy_info,
                "policy_loss": policy_loss,
                "entropy": mean(entropy),
                "advantage_abs": mean(jnp.abs(advantage)),
                "prediction_loss": prediction_loss,
                # 今の画像をそのまま次の画像の予測としたときの誤差。これを下回れば、変化を予測できている
                "prediction_copy_loss": mean(jnp.mean((current - target) ** 2, (1, 2))),
                "valid_ticks": valid.sum(),
            }
            return loss, (info, sg(value_stats))

        def learn(params, opt_state, stats, const, start_state, segment, batch):
            grads, (info, value_stats) = jax.grad(loss_fn, has_aux=True)(
                params, stats, const, start_state, segment, batch
            )
            head_params = {k: v for k, v in params.items() if k != "lm"}
            info["lm_grad_norm"] = nn.global_norm(grads["lm"])
            # off_policy と同じく、方策の勾配は残りのヘッドと別にクリップする
            head_grads, info["head_grad_norm"] = nn.clip_by_global_norm(
                {k: v for k, v in grads.items() if k not in ("lm", "policy")}, max_grad_norm
            )
            head_grads["policy"], info["policy_grad_norm"] = nn.clip_by_global_norm(
                grads["policy"], max_grad_norm
            )
            lm_updates, lm_state = lm_opt.update(grads["lm"], opt_state["lm"], params["lm"])
            head_updates, head_state = head_opt.update(head_grads, opt_state["heads"], head_params)
            info["lm_update_norm"] = nn.global_norm(lm_updates)
            new_params = {
                "lm": optax.apply_updates(params["lm"], lm_updates),
                **optax.apply_updates(head_params, head_updates),
            }
            info = {f"losses/{k}": v for k, v in info.items()}
            return new_params, {"lm": lm_state, "heads": head_state}, value_stats, info

        return jax.jit(learn, donate_argnums=(0, 1))

    def parameter_count(self) -> int:
        return sum(x.size for x in jax.tree.leaves(self.params))

    def eval(self) -> None:
        """評価モードにする。入力の正規化の統計を進めず、エージェントは学習しなくなる。"""
        self.training = False
        cfg = {**self.cfg, "training": False}
        self._infer = jax.jit(lambda *inputs: self._infer_impl(cfg, *inputs))
