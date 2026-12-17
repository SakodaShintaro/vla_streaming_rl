# SPDX-License-Identifier: MIT
"""VLA のエージェント。凍結した VLM が観測を読み、ヘッドがリプレイバッファから off-policy で学ぶ。

毎ティック、観測を読んでバッファに積み、積んだ遷移の優先度をその時点の TD 誤差で入れ、``learning_starts`` を
過ぎていればバッファから引いたバッチで 1 回更新してから、最新の窓から行動を選ぶ。``learning_starts`` までは一様乱数の行動を返す。最適化は actor・
critic（価値ヘッド）・LoRA の 3 つの AdamW で、勾配は方策ヘッド、それ以外のヘッドとエンコーダ、LoRA の
3 組に分けてクリップする。

``vla.use_lora_gdn`` なら、エンコーダは LoRA 付きの GDN の層を持ち、その再帰の状態をティックをまたいで
持ち越す。``streaming_update`` なら、毎ティック、最新の窓をリプレイのバッチに 1 サンプル足し、その勾配が
LoRA まで届く。
"""

from typing import Any

import gymnasium as gym
import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import optax
import torch

from vla_streaming_rl.agents.step_result import StepResult
from vla_streaming_rl.jax_vla.encoder import IM_START
from vla_streaming_rl.jax_vla.network import ACTOR_KEYS, CRITIC_KEYS, JaxVLANetwork
from vla_streaming_rl.jax_vla.replay_buffer import ReplayBuffer
from vla_streaming_rl.reward_scaler import FixedRewardScaler, RewardScaler
from vla_streaming_rl.scalar_obs import read_scalar_obs


class JaxVLAAgent:
    def __init__(
        self,
        *,
        action_space: gym.spaces.Box,
        image_names: tuple[str, ...],
        network: JaxVLANetwork,
        normalizing_by_return: bool,
        reward_scaler: RewardScaler | FixedRewardScaler,
        learning_starts: int,
        batch_size: int,
        max_grad_norm: float,
        use_done: bool,
        actor_lr: float,
        critic_lr: float,
        lora_lr: float,
        lora_beta1: float,
        weight_decay: float,
        buffer_size: int,
        priority_alpha: float,
        priority_beta: float,
        priority_epsilon: float,
        reset_on_episode_end: bool,
        streaming_update: bool,
        instruction: str,
    ) -> None:
        self.network = network
        self.image_names = image_names
        self.instruction = instruction
        self.normalizing_by_return = normalizing_by_return
        self.use_done = use_done
        self.reset_on_episode_end = reset_on_episode_end
        self.reward_scaler = reward_scaler
        self.learning_starts = learning_starts
        self.batch_size = batch_size
        self.is_learning = False
        self.streaming_update = streaming_update
        # RTRL で学ぶのは LoRA なので、LoRA がなければ使えない
        assert network.use_lora_gdn or not streaming_update

        actor_opt = optax.adamw(actor_lr, weight_decay=weight_decay)
        critic_opt = optax.adamw(critic_lr, weight_decay=weight_decay)
        # LoRA の勾配は 1 ティックごとのばらつきが大きいので、1 次のモーメントを長く平均する
        lora_opt = optax.adamw(lora_lr, b1=lora_beta1, b2=0.999, weight_decay=weight_decay)
        params = network.params
        self.opt_state = {
            "actor": actor_opt.init({k: params[k] for k in ACTOR_KEYS}),
            "critic": critic_opt.init({k: params[k] for k in CRITIC_KEYS}),
        }
        if network.use_lora_gdn:
            self.opt_state["lora"] = lora_opt.init(network.lora)
        self._learn_step, self._td_error = network.make_learn(
            actor_opt, critic_opt, lora_opt, max_grad_norm
        )

        self.action_low = action_space.low
        self.action_high = action_space.high
        self.action_scale = (action_space.high - action_space.low) / 2.0
        self.action_bias = (action_space.high + action_space.low) / 2.0

        # 状態の窓（今のステップだけ）と、その後の遷移の結果の 1 行
        self.window_len = 2
        self.rb = ReplayBuffer(
            size=buffer_size,
            seq_len=self.window_len,
            obs_shape=network.representation_shape(),
            video_shape=network.video_latent_shape(),
            action_shape=action_space.shape,
            priority_alpha=priority_alpha,
            priority_beta=priority_beta,
            priority_epsilon=priority_epsilon,
        )
        self.prev_action = np.zeros(action_space.shape, dtype=np.float32)
        self._previous_done = True
        self._episode_start = True
        # 最新のティックの表現（バッファに積んだのと同じ bf16 のもの）
        self.latest_image: jax.Array | None = None
        self.last_features: jax.Array | None = None
        # 予測ヘッドが video なら、前のティックに状態と選んだ行動から予測した今のティックの観測の画像を
        # パネルに出す（1 ティック遅れで、同じ時刻の観測と並べて見比べられる）
        self.show_video_prediction = network.video_vae is not None
        self.predicted_images: np.ndarray | None = None

    def step(
        self,
        global_step: int,
        obs: dict[str, Any],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> StepResult:
        metrics = self._observe(obs, reward, terminated, truncated, info)
        if (
            global_step >= self.learning_starts
            and self.rb.num_stored() >= self.batch_size + self.rb.seq_len
        ):
            metrics.update(self._learn(global_step))
        return self._act(global_step, metrics)

    def select_action(
        self,
        global_step: int,
        obs: dict[str, Any],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> StepResult:
        metrics = self._observe(obs, reward, terminated, truncated, info)
        return self._act(global_step, metrics)

    def on_episode_end(self, score: float) -> None:
        if self.normalizing_by_return:
            self.reward_scaler.update(score)

    def optimizer_state_dict(self) -> dict:
        return jax.tree.map(np.asarray, self.opt_state)

    def load_optimizer_state_dict(self, state: dict) -> None:
        self.opt_state = jax.tree.map(
            lambda current, saved: jnp.asarray(saved, dtype=current.dtype), self.opt_state, state
        )

    ####################
    # Internal methods #
    ####################

    def _normalize(self, reward: np.ndarray) -> np.ndarray:
        return self.reward_scaler.normalize(
            torch.from_numpy(np.asarray(reward, dtype=np.float32))
        ).numpy()

    def _batch(self, data: dict) -> dict:
        return {
            "obs": data["obs"],
            "video": data["video"],
            "actions": data["actions"],
            "rewards": self._normalize(data["rewards"]),
            "dones": data["dones"],
            "scalar_obs": data["scalar_obs"],
            "weights": data["weights"],
        }

    def _prioritize_latest(self) -> None:
        """積んだばかりの遷移の優先度を、今の TD 誤差で入れる。"""
        latest = self.rb.get_latest(self.window_len)
        network = self.network
        network.key, key = jax.random.split(network.key)
        td_error = self._td_error(
            network.params, network.stats, key, self._batch(latest), network.const
        )
        self.rb.update_priorities(latest["start_indices"], np.asarray(td_error))

    def _learn(self, global_step: int) -> dict[str, float]:
        if not self.is_learning:
            print(f"Start learning at global step {global_step}.")
            self.is_learning = True
        data = self.rb.sample(self.batch_size)
        metrics = self.rb.batch_stats(data)
        batch = self._batch(data)
        streaming = None
        # エピソードをまたぐ窓では学習しない
        if self.streaming_update and not self._episode_start:
            latest = self.rb.get_latest(self.window_len)
            streaming = {
                "inputs": self.network.previous_inputs,
                "next_obs": self.latest_image,
                "video": latest["video"][0],
                "actions": latest["actions"][0],
                "rewards": self._normalize(latest["rewards"][0]),
                "dones": latest["dones"][0],
                "scalar_obs": latest["scalar_obs"][0],
            }
        self.network.key, key = jax.random.split(self.network.key)
        network = self.network
        (network.params, lora, self.opt_state, network.stats, info, td_error) = self._learn_step(
            network.params,
            network.lora,
            self.opt_state,
            network.stats,
            key,
            batch,
            streaming,
            network.const,
        )
        network.lora = lora
        info, td_error = jax.device_get((info, td_error))
        metrics.update({k: float(v) for k, v in info.items()})
        if self.streaming_update and streaming is None:
            # LoRA の勾配がないティックのノルムは 0
            metrics["losses/lora_grad_norm"] = 0.0
        self.rb.update_priorities(data["start_indices"], td_error)
        return metrics

    def _act(self, global_step: int, metrics: dict) -> StepResult:
        warmup = global_step < self.learning_starts
        latest = self.rb.get_latest(1)
        action, value_report, features = self.network.infer(
            self.latest_image,
            latest["actions"][0, 0],
            self._normalize(latest["rewards"][0, 0]),
            latest["scalar_obs"][0, 0],
            warmup,
        )
        self.last_features = features
        metrics.update(value_report)
        panels = {}
        if self.show_video_prediction:
            panels["predicted"] = self._prediction_panel(features, action)
        action = np.clip(
            action * self.action_scale + self.action_bias, self.action_low, self.action_high
        )
        self.prev_action = action
        return StepResult(
            action=action, metrics=metrics, panels=panels, texts={"prompt": self.instruction}
        )

    def _prediction_panel(self, state: jax.Array, action: np.ndarray) -> np.ndarray:
        """前のティックに予測した、今のティックの観測の画像を縦に積んだパネル (H * n, W, 3)。エピソードの
        始め（前のティックの予測が別のエピソードのもの）と最初のティックは黒。あわせて、今の状態と選んだ
        行動（[-1, 1] に正規化したもの。リプレイバッファに積む遷移の行動と同じ）から次のティックの予測を作る。"""
        if self.predicted_images is None or self._episode_start:
            shape = self.network.video_vae.image_shape
            images = np.zeros((len(self.image_names), *shape), dtype=np.float32)
        else:
            images = self.predicted_images
        self.predicted_images = self.network.predict_video(state, np.clip(action, -1.0, 1.0))
        return np.concatenate(list(images.transpose(0, 2, 3, 1)), axis=0)

    def _observe(
        self, obs: dict[str, Any], reward: float, terminated: bool, truncated: bool, info: dict
    ) -> dict[str, float]:
        episode_done = terminated or truncated
        self._episode_start = self._previous_done
        reset_state = self._episode_start and self.reset_on_episode_end
        self._previous_done = episode_done

        shaped_reward = info["shaped_reward"]
        if not self.normalizing_by_return:
            self.reward_scaler.update(shaped_reward)
        metrics = {
            "shaped_reward": shaped_reward,
            "action_norm": float(np.linalg.norm(self.prev_action)),
            **{f"action_{i}": float(value) for i, value in enumerate(self.prev_action)},
            "processed_reward": float(self._normalize(np.float32(shaped_reward))),
        }

        images = [obs[name] for name in self.image_names]
        scalar_obs = read_scalar_obs(obs)
        normalized_action = ((self.prev_action - self.action_bias) / self.action_scale).astype(
            np.float32
        )
        # エピソードの始めは user ターンを開いて指示の文から読ませる。他のステップでは空にする
        instruction = f"{IM_START}user\n{self.instruction}\n" if self._episode_start else ""
        image = self.network.represent(
            images,
            scalar_obs,
            normalized_action,
            shaped_reward,
            instruction,
            reset_state,
        )
        self.latest_image = image.astype(jnp.bfloat16)
        video = np.asarray(self.network.encode_video(images)).astype(ml_dtypes.bfloat16)
        self.rb.add(
            np.asarray(self.latest_image).astype(ml_dtypes.bfloat16),
            video,
            shaped_reward,
            episode_done if self.use_done else False,
            normalized_action,
            scalar_obs,
        )
        if self.rb.num_stored() >= self.window_len:
            self._prioritize_latest()
        return metrics
