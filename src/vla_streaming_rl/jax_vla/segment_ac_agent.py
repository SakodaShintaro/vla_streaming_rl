# SPDX-License-Identifier: MIT
"""連続するティックの区間ごとに学ぶ VLA のエージェント（リプレイなし）。

毎ティック、観測を読んで行動を選び、読んだトークン・行動・結果をためる。``segment_ticks`` ティックたまり、その次の
観測を読んだら、その区間で 1 回だけ更新して捨てる。区間は重ならない。更新の中身は ``SegmentACNetwork`` が持つ。

流れの状態はエピソードをまたいで持ち越すので、区間もエピソードの境目をまたぐ。エピソードの終わりの観測の
次のティックはリセットの観測で、行動の結果ではないので、その遷移は学習に使わない。
"""

from typing import Any

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np

from vla_streaming_rl.agents.step_result import StepResult
from vla_streaming_rl.jax_vla import qwen
from vla_streaming_rl.jax_vla.encoder import IM_START
from vla_streaming_rl.jax_vla.segment_ac_network import SegmentACNetwork
from vla_streaming_rl.reward_scaler import TraceRewardScaler
from vla_streaming_rl.scalar_obs import read_scalar_obs

# 区間のトークンの列を詰め物でそろえる長さの単位。長さの種類だけ学習の関数をコンパイルするので、粗くする
SEGMENT_BUCKET = 1024
assert SEGMENT_BUCKET % qwen.QUERY_CHUNK == 0 and SEGMENT_BUCKET % qwen.CHUNK == 0


def build_segment(ticks: list[dict], cache_index: np.ndarray, capacity: int, text_config: dict):
    """ティックごとの ``StreamEncoder.latest_step`` を 1 本につなぎ、``qwen.segment_forward`` の入力にする。"""
    lengths = [len(tick["ids"]) for tick in ticks]
    length = sum(lengths)
    L = -(-length // SEGMENT_BUCKET) * SEGMENT_BUCKET
    pad = L - length
    starts = np.repeat([tick["tokens_before"] for tick in ticks], lengths)
    cos, sin = qwen.text_rope_tables(
        np.concatenate([tick["positions"] for tick in ticks]), text_config
    )

    def padded(x, dtype):
        width = [(0, pad)] + [(0, 0)] * (x.ndim - 1)
        return jnp.asarray(np.pad(x, width), dtype=dtype)

    return {
        "ids": padded(np.concatenate([tick["ids"] for tick in ticks]), jnp.int32),
        "image_index": jnp.asarray(
            np.nonzero(np.concatenate([tick["image"] for tick in ticks]))[0], dtype=jnp.int32
        ),
        "image_tokens": jnp.concatenate([tick["image_tokens"] for tick in ticks]),
        "cos": padded(cos, jnp.bfloat16),
        "sin": padded(sin, jnp.bfloat16),
        "valid": jnp.arange(L) < length,
        "length": jnp.asarray(length, dtype=jnp.int32),
        "token_index": jnp.asarray(ticks[0]["tokens_before"] + np.arange(L), dtype=jnp.int32),
        # 行動のときと同じく、ティックの直前までの capacity 個と、そのティックのトークンだけを読む
        "first_visible": padded(starts - capacity, jnp.int32),
        "cache_index": jnp.asarray(cache_index, dtype=jnp.int32),
    }


class SegmentACAgent:
    def __init__(
        self,
        *,
        action_space: gym.spaces.Box,
        image_names: tuple[str, ...],
        network: SegmentACNetwork,
        gamma: float,
        use_done: bool,
        segment_ticks: int,
        instruction: str,
    ) -> None:
        assert segment_ticks >= 1, segment_ticks
        self.network = network
        self.image_names = image_names
        self.instruction = instruction
        self.use_done = use_done
        self.segment_ticks = segment_ticks
        self.reward_scaler = TraceRewardScaler(gamma)
        self.opt_state = network.init_optimizer()
        self._learn_step = network.make_learn()

        self.action_low = action_space.low
        self.action_high = action_space.high
        self.action_scale = (action_space.high - action_space.low) / 2.0
        self.action_bias = (action_space.high + action_space.low) / 2.0

        self.prev_action = np.zeros(action_space.shape, dtype=np.float32)
        self._previous_done = True
        self.last_features: jax.Array | None = None
        # 今の区間のティックと、その最初のティックを読む前の流れの状態
        self.ticks: list[dict] = []
        self.start: dict | None = None
        # 区間の次のティックを読む前の流れの状態（次の区間の始め）
        self.next_start: dict | None = None

    def step(
        self,
        global_step: int,
        obs: dict[str, Any],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> StepResult:
        """前の行動の結果を観測し、次の行動を選ぶ。区間がたまっていれば 1 回学ぶ。"""
        del global_step, reward
        episode_end = terminated or truncated
        self.reward_scaler.update(info["shaped_reward"], episode_end)
        return self._tick(obs, episode_end, info, True)

    def select_action(
        self,
        global_step: int,
        obs: dict[str, Any],
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> StepResult:
        """エピソードの最初の観測と、評価。直前のティックの行動の結果としては扱わない。学習モードなら、区間の
        ティックには数えるので、区間がたまっていれば 1 回学ぶ。"""
        del global_step, reward
        return self._tick(obs, terminated or truncated, info, False)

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

    def _tick(self, obs: dict[str, Any], episode_end: bool, info: dict, is_result: bool):
        """``is_result`` は、この観測が直前のティックの行動の結果か（リセットの観測なら偽）。"""
        network = self.network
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
        if network.training:
            if len(self.ticks) == 0:
                self.start = network.encoder.snapshot()
            elif len(self.ticks) == self.segment_ticks:
                self.next_start = network.encoder.snapshot()

        scalar_obs = read_scalar_obs(obs)
        prev_action = ((self.prev_action - self.action_bias) / self.action_scale).astype(np.float32)
        image = network.represent(
            [obs[name] for name in self.image_names],
            scalar_obs,
            prev_action,
            shaped_reward,
            # エピソードの始めは user ターンを開いて指示の文から読ませる。他のステップでは空にする
            f"{IM_START}user\n{self.instruction}\n" if episode_start else "",
            False,
        )
        prev_reward = np.array([scaled_reward], dtype=np.float32)
        sample, value, value_report, self.last_features = network.infer(
            image, prev_action, prev_reward, scalar_obs
        )
        metrics.update(value_report)
        action = np.clip(
            sample * self.action_scale + self.action_bias, self.action_low, self.action_high
        )
        self.prev_action = action

        if network.training:
            if len(self.ticks) > 0:
                self.ticks[-1].update(
                    reward=scaled_reward if is_result else 0.0,
                    done=float(is_result and episode_end and self.use_done),
                    episode_end=is_result and episode_end,
                    is_valid=float(is_result),
                )
            self.ticks.append(
                {
                    **network.encoder.latest_step,
                    "prev_action": prev_action,
                    "prev_reward": prev_reward,
                    "scalar_obs": scalar_obs,
                    "sample": sample,
                    "action": ((action - self.action_bias) / self.action_scale).astype(np.float32),
                    "value": value,
                }
            )
            if len(self.ticks) == self.segment_ticks + 1:
                metrics.update(self._learn())
        return StepResult(
            action=action, metrics=metrics, panels={}, texts={"prompt": self.instruction}
        )

    def _learn(self) -> dict[str, float]:
        """たまった区間で 1 回更新し、区間の次のティックから新しい区間を始める。"""
        network = self.network
        ticks, following = self.ticks[:-1], self.ticks[-1]

        def stack(name: str) -> np.ndarray:
            return np.stack([np.asarray(tick[name], dtype=np.float32) for tick in ticks])

        batch = {
            "prev_actions": stack("prev_action"),
            "prev_rewards": stack("prev_reward"),
            "scalar_obs": stack("scalar_obs"),
            "samples": stack("sample"),
            "actions": stack("action"),
            "rewards": stack("reward"),
            "done": stack("done"),
            "episode_end": np.array([tick["episode_end"] for tick in ticks]),
            "valid": stack("is_valid"),
            "next_vision": jnp.stack([tick["image_tokens"] for tick in self.ticks[1:]]).astype(
                jnp.float32
            ),
            "bootstrap": np.float32(following["value"]),
        }
        segment = build_segment(
            ticks,
            self.start["cache_index"],
            network.encoder.capacity,
            network.encoder.text_config,
        )
        network.params, self.opt_state, network.stats["value"], info = self._learn_step(
            network.params,
            self.opt_state,
            network.stats,
            network.learn_const(),
            self.start["state"],
            segment,
            batch,
        )
        network.sync_reader()
        self.ticks = [following]
        self.start, self.next_start = self.next_start, None
        return {k: float(v) for k, v in jax.device_get(info).items()}
