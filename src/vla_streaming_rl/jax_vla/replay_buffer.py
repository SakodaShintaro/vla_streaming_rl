# SPDX-License-Identifier: MIT
"""観測の表現と遷移を持つリプレイバッファ（numpy でホストのメモリに持つ）。

行の持ち方（行 t には、時刻 t に行動を選ぶ直前に見えるもの: 時刻 t の観測・報酬・終端と、時刻 t - 1 に選んだ
行動）、窓の引き方（Prioritized Experience Replay の proportional 版）、引いてよい窓の条件を決める。
観測の表現と、動画予測の目標にする画像の VAE の潜在は bf16 で持つ（VAE を使わないなら潜在は幅 0）。
"""

import ml_dtypes
import numpy as np

from vla_streaming_rl.scalar_obs import SCALAR_OBS_DIM


class ReplayBuffer:
    def __init__(
        self,
        size: int,
        seq_len: int,
        obs_shape: tuple[int, ...],
        video_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        priority_alpha: float,
        priority_beta: float,
        priority_epsilon: float,
    ) -> None:
        assert seq_len <= size, "Replay buffer size must be >= sequence length."
        assert seq_len >= 2, "The window needs a state slot before the transition's end."
        self.size = size
        self.seq_len = seq_len
        self.priority_alpha = priority_alpha
        self.priority_beta = priority_beta
        self.priority_epsilon = priority_epsilon
        self.observations = np.zeros((size, *obs_shape), dtype=ml_dtypes.bfloat16)
        self.video = np.zeros((size, *video_shape), dtype=ml_dtypes.bfloat16)
        self.rewards = np.zeros((size, 1), dtype=np.float32)
        self.dones = np.zeros((size, 1), dtype=np.float32)
        self.actions = np.zeros((size, *action_shape), dtype=np.float32)
        self.scalar_obs = np.zeros((size, SCALAR_OBS_DIM), dtype=np.float32)
        self.priorities = np.zeros(size, dtype=np.float32)
        self.idx = 0
        self.full = False

    def num_stored(self) -> int:
        return self.size if self.full else self.idx

    def add(
        self,
        obs: np.ndarray,
        video: np.ndarray,
        reward: float,
        done: bool,
        action: np.ndarray,
        scalar_obs: np.ndarray,
    ) -> None:
        self.observations[self.idx] = obs
        self.video[self.idx] = video
        self.rewards[self.idx] = reward
        self.dones[self.idx] = done
        self.actions[self.idx] = action
        self.scalar_obs[self.idx] = scalar_obs
        self.idx = (self.idx + 1) % self.size
        self.full = self.full or self.idx == 0

    def _gather(self, indices: np.ndarray, weights: np.ndarray) -> dict:
        return {
            "obs": self.observations[indices],
            "video": self.video[indices],
            "rewards": self.rewards[indices],
            "dones": self.dones[indices],
            "actions": self.actions[indices],
            "scalar_obs": self.scalar_obs[indices],
            "start_indices": indices[:, 0],
            "weights": weights.astype(np.float32),
        }

    def valid_start_indices(self) -> np.ndarray:
        """学習のバッチを引いてよい窓の先頭。"""
        curr_size = self.num_stored()
        starts = np.arange(0, curr_size - self.seq_len + 1)
        state_slot = self.seq_len - 2
        cumulative_dones = np.concatenate([[0.0], np.cumsum(self.dones[:curr_size, 0])])
        crosses_episode = (
            cumulative_dones[starts + self.seq_len - 1] - cumulative_dones[starts + state_slot]
        ) > 0
        crosses_head = (
            (starts <= self.idx - 1) & (starts + self.seq_len - 1 >= self.idx)
            if self.full
            else np.zeros_like(crosses_episode)
        )
        return starts[~(crosses_episode | crosses_head)]

    def sample(self, batch_size: int) -> dict:
        assert self.num_stored() >= self.seq_len, "Not enough data to sample a sequence."
        valid_starts = self.valid_start_indices()
        assert valid_starts.size > 0, "No window of the buffer stays inside one episode."
        scaled = self.priorities[valid_starts].astype(np.float64) ** self.priority_alpha
        probs = scaled / scaled.sum()
        picks = np.random.choice(valid_starts.size, batch_size, replace=True, p=probs)
        weights = (valid_starts.size * probs[picks]) ** -self.priority_beta
        weights = weights / (valid_starts.size * probs.min()) ** -self.priority_beta
        seq_indices = valid_starts[picks][:, None] + np.arange(self.seq_len)[None]
        return self._gather(seq_indices, weights)

    def update_priorities(self, start_indices: np.ndarray, td_errors: np.ndarray) -> None:
        """窓の先頭の行に、その窓の優先度を入れる。積んだばかりの行で終わる窓は、引かれる前に ``get_latest``
        の窓の TD 誤差でここに入れる。"""
        priorities = np.abs(td_errors) + self.priority_epsilon
        self.priorities[start_indices] = priorities

    def batch_stats(self, data: dict) -> dict[str, float]:
        """引いたバッチがバッファ全体と比べてどこに偏っているか（報酬を正規化する前のバッチ）。"""
        stored = self.num_stored()
        starts = data["start_indices"]
        age = (self.idx - 1 - starts) % self.size
        return {
            "replay/age_mean": float(age.mean()),
            "replay/terminal_frac": float(data["dones"][:, -1, 0].mean()),
            "replay/terminal_frac_buffer": float(self.dones[:stored, 0].mean()),
            "replay/event_frac": float((np.abs(data["rewards"][:, -1, 0]) > 0.3).mean()),
            "replay/event_frac_buffer": float((np.abs(self.rewards[:stored, 0]) > 0.3).mean()),
            "replay/priority_mean": float(self.priorities[starts].mean()),
            "replay/priority_mean_buffer": float(self.priorities[:stored].mean()),
        }

    def get_latest(self, seq_len: int) -> dict:
        indices = (self.idx - seq_len + np.arange(seq_len)) % self.size
        return self._gather(indices[None], np.ones(1))
