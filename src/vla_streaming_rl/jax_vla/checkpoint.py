# SPDX-License-Identifier: MIT
"""VLA の学習する重みと最適化器の状態の保存と読み込み。

ファイル名は checkpoint.pt と optimizer.pt で、中身は numpy の配列の木を pickle したもの。
"""

import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from vla_streaming_rl.jax_vla.off_policy_agent import OffPolicyAgent
from vla_streaming_rl.jax_vla.off_policy_network import OffPolicyNetwork
from vla_streaming_rl.jax_vla.segment_ac_agent import SegmentACAgent
from vla_streaming_rl.jax_vla.segment_ac_network import SegmentACNetwork
from vla_streaming_rl.jax_vla.streaming_ac_network import StreamingACNetwork
from vla_streaming_rl.jax_vla.streaming_agent import StreamingAgent
from vla_streaming_rl.jax_vla.streaming_pathwise_network import StreamingPathwiseNetwork

Network = OffPolicyNetwork | StreamingACNetwork | StreamingPathwiseNetwork | SegmentACNetwork
Agent = OffPolicyAgent | StreamingAgent | SegmentACAgent


def _weights(network: Network) -> dict:
    return {
        "params": network.params,
        "lora": network.lora,
        "stats": network.stats,
    }


def save_checkpoint(result_dir: Path, network: Network, agent: Agent) -> None:
    with open(result_dir / "checkpoint.pt", "wb") as f:
        pickle.dump(jax.tree.map(np.asarray, _weights(network)), f)
    with open(result_dir / "optimizer.pt", "wb") as f:
        pickle.dump(agent.optimizer_state_dict(), f)


def load_checkpoint_weights(checkpoint_path: Path, network: Network) -> None:
    """checkpoint.pt を読む。木の形が今のネットワークと違えば jax.tree.map が落ちる。"""
    with open(checkpoint_path, "rb") as f:
        saved = pickle.load(f)
    # 以前の形式は、凍結した LoRA の A を別に持つ。LoRA のないもの（空）だけ読める
    if "lora_frozen" in saved:
        assert saved.pop("lora_frozen") == [], (
            "LoRA の A を凍結していたときのチェックポイントは読めない"
        )
    loaded = jax.tree.map(
        lambda current, value: jnp.asarray(value, dtype=current.dtype), _weights(network), saved
    )
    network.params = loaded["params"]
    network.lora = loaded["lora"]
    network.stats = loaded["stats"]
    if isinstance(network, SegmentACNetwork):
        network.sync_reader()
    print(f"Loaded {len(jax.tree.leaves(saved))} weight arrays from {checkpoint_path}")


def load_optimizer_state(optimizer_path: Path, agent: Agent) -> None:
    with open(optimizer_path, "rb") as f:
        agent.load_optimizer_state_dict(pickle.load(f))


def parameter_count(network: Network) -> int:
    return network.parameter_count()


def load_global_step(run_dir: Path) -> int:
    """チェックポイントを書いたときの学習ステップ（train_state.json から）。"""
    train_state_path = run_dir / "train_state.json"
    assert train_state_path.exists(), f"{train_state_path} not found"
    return int(json.loads(train_state_path.read_text())["global_step"])
