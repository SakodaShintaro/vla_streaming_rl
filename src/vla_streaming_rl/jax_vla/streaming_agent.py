# SPDX-License-Identifier: MIT
"""最新の遷移だけから学ぶ VLA のエージェント（リプレイなし）。

毎ティック、観測を読み、その観測で次の行動を方策から引き、前のティックからの遷移 1 つで 1 回更新する。更新の
中身はネットワーク（``StreamingACNetwork`` か ``StreamingPathwiseNetwork``）が持つ。

``vla.use_lora_gdn`` なら、エンコーダは LoRA 付きの GDN の層を持ち、その再帰の状態をティックをまたいで
持ち越す。LoRA は価値のネットワークの一部として、同じ適格度トレースで学ぶ。
"""

from typing import Any

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np

from vla_streaming_rl.agents.step_result import StepResult
from vla_streaming_rl.jax_vla.encoder import IM_START
from vla_streaming_rl.jax_vla.pose import POSE_DIM, absolute_pose, relative_pose
from vla_streaming_rl.jax_vla.streaming_ac_network import StreamingACNetwork
from vla_streaming_rl.jax_vla.streaming_pathwise_network import StreamingPathwiseNetwork
from vla_streaming_rl.reward_scaler import TraceRewardScaler
from vla_streaming_rl.scalar_obs import SCALAR_OBS_DIM, read_scalar_obs


class StreamingAgent:
    def __init__(
        self,
        *,
        action_space: gym.spaces.Box,
        image_names: tuple[str, ...],
        network: StreamingACNetwork | StreamingPathwiseNetwork,
        gamma: float,
        use_done: bool,
        reset_on_episode_end: bool,
        instruction: str,
        pose_position_scale: float | None,
    ) -> None:
        """``pose_position_scale`` が None でなければ、毎ステップ info から始めの姿勢に対する相対姿勢を
        作って遷移に入れる（補助損失の教師）。None なら 0 を入れる。"""
        self.network = network
        self.pose_position_scale = pose_position_scale
        # エピソードの始めの姿勢 (x, z, yaw)
        self.initial_pose: tuple[float, float, float] | None = None
        self.image_names = image_names
        self.instruction = instruction
        self.use_done = use_done
        self.reset_on_episode_end = reset_on_episode_end
        self.reward_scaler = TraceRewardScaler(gamma)
        self.opt_state = network.init_optimizer()
        self._learn_step = network.make_learn()

        self.action_low = action_space.low
        self.action_high = action_space.high
        self.action_scale = (action_space.high - action_space.low) / 2.0
        self.action_bias = (action_space.high + action_space.low) / 2.0

        # 前のティックと今のティックの 2 行。行 t には、時刻 t に行動を選ぶ直前に見えるもの（時刻 t の観測の
        # 表現・スケールした報酬・スカラーの観測と、時刻 t - 1 に選んだ行動）
        self.window = {
            "obs": jnp.zeros((2, *network.representation_shape()), dtype=jnp.bfloat16),
            "actions": np.zeros((2, *action_space.shape), dtype=np.float32),
            "samples": np.zeros((2, *action_space.shape), dtype=np.float32),
            "rewards": np.zeros((2, 1), dtype=np.float32),
            "scalar_obs": np.zeros((2, SCALAR_OBS_DIM), dtype=np.float32),
            "pose": np.zeros((2, POSE_DIM), dtype=np.float32),
        }
        self.prev_action = np.zeros(action_space.shape, dtype=np.float32)
        # prev_action を選んだときの方策のサンプル（行動の範囲に切り詰める前）
        self.prev_sample = np.zeros(action_space.shape, dtype=np.float32)
        self._previous_done = True
        self.last_features: jax.Array | None = None

    def step(
        self,
        global_step: int,
        obs: dict[str, Any],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> StepResult:
        """前の行動の結果を観測し、次の行動を選び、その遷移で 1 回学ぶ。"""
        del global_step
        episode_end = terminated or truncated
        self.reward_scaler.update(info["shaped_reward"], episode_end)
        metrics = self._observe(obs, episode_end, info)
        result = self._act(metrics)
        metrics.update(self._learn(episode_end))
        return result

    def select_action(
        self,
        global_step: int,
        obs: dict[str, Any],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> StepResult:
        """観測して行動を選ぶだけで、学ばない（エピソードの最初の観測と、評価）。"""
        del global_step, reward
        metrics = self._observe(obs, terminated or truncated, info)
        return self._act(metrics)

    def on_episode_end(self, score: float) -> None:
        """エピソードの収益は使わない（報酬の尺度は毎ステップの報酬のトレースから取る）。"""
        del score

    def optimizer_state_dict(self) -> dict:
        return jax.tree.map(np.asarray, self.opt_state)

    def load_optimizer_state_dict(self, state: dict) -> None:
        self.opt_state = jax.tree.map(
            lambda current, saved: jnp.asarray(saved, dtype=current.dtype), self.opt_state, state
        )

    ####################
    # Internal methods #
    ####################

    def _learn(self, episode_end: bool) -> dict[str, float]:
        network = self.network
        network.key, key = jax.random.split(network.key)
        transition = {
            **self.window,
            "next_action": self._normalized(self.prev_action),
            "done": np.float32(episode_end and self.use_done),
            "episode_end": episode_end,
        }
        network.params, network.lora, self.opt_state, network.stats, info = self._learn_step(
            network.params,
            network.lora,
            self.opt_state,
            network.stats,
            key,
            transition,
            network.previous_inputs,
            network.const,
        )
        return {k: float(v) for k, v in jax.device_get(info).items()}

    def _normalized(self, action: np.ndarray) -> np.ndarray:
        return ((action - self.action_bias) / self.action_scale).astype(np.float32)

    def _act(self, metrics: dict) -> StepResult:
        self.prev_sample, value_report, features = self.network.infer(
            self.window["obs"][1],
            self.window["actions"][1],
            self.window["rewards"][1],
            self.window["scalar_obs"][1],
        )
        self.last_features = features
        metrics.update(value_report)
        action = np.clip(
            self.prev_sample * self.action_scale + self.action_bias,
            self.action_low,
            self.action_high,
        )
        self.prev_action = action
        return StepResult(
            action=action, metrics=metrics, panels={}, texts={"prompt": self.instruction}
        )

    def _observe(self, obs: dict[str, Any], episode_end: bool, info: dict) -> dict[str, float]:
        episode_start = self._previous_done
        self._previous_done = episode_end

        shaped_reward = info["shaped_reward"]
        scaled_reward = self.reward_scaler.scale(shaped_reward)
        metrics = {
            "shaped_reward": shaped_reward,
            "action_norm": float(np.linalg.norm(self.prev_action)),
            **{f"action_{i}": float(value) for i, value in enumerate(self.prev_action)},
            "processed_reward": scaled_reward,
        }

        if self.pose_position_scale is None:
            pose = np.zeros(POSE_DIM, dtype=np.float32)
        else:
            current_pose = absolute_pose(info)
            if episode_start:
                self.initial_pose = current_pose
            pose = relative_pose(self.initial_pose, current_pose, self.pose_position_scale)

        images = [obs[name] for name in self.image_names]
        scalar_obs = read_scalar_obs(obs)
        normalized_action = self._normalized(self.prev_action)
        # エピソードの始めは user ターンを開いて指示の文から読ませる。他のステップでは空にする
        instruction = f"{IM_START}user\n{self.instruction}\n" if episode_start else ""
        image = self.network.represent(
            images,
            scalar_obs,
            normalized_action,
            shaped_reward,
            instruction,
            episode_start and self.reset_on_episode_end,
        )
        self.window = {
            "obs": jnp.stack([self.window["obs"][1], image.astype(jnp.bfloat16)]),
            "actions": np.stack([self.window["actions"][1], normalized_action]),
            "samples": np.stack([self.window["samples"][1], self.prev_sample]),
            "rewards": np.stack(
                [self.window["rewards"][1], np.array([scaled_reward], dtype=np.float32)]
            ),
            "scalar_obs": np.stack([self.window["scalar_obs"][1], scalar_obs]),
            "pose": np.stack([self.window["pose"][1], pose]),
        }
        return metrics
