# SPDX-License-Identifier: MIT
"""相対姿勢の補助損失。

教師はエピソードの始めの姿勢から見た今の相対姿勢（エージェントが env の info から作る）。ネットワークは、エンコーダが
作る状態から小さな MLP の回帰ヘッドで教師を回帰し、その勾配でエンコーダと回帰ヘッドを、TD の更新とは別の最適化器の
状態で更新する。streaming のネットワーク（``StreamingACNetwork`` と ``StreamingPathwiseNetwork``）が共有する。
"""

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig

from vla_streaming_rl.jax_vla import heads, nn

# 補助損失の教師の相対姿勢の幅（前方・右方向の相対位置、相対向きの sin と cos）
POSE_DIM = 4
# 補助損失で学ぶパラメータ（エンコーダと回帰ヘッド）
POSE_AUX_KEYS = ("encoder", "pose")


def absolute_pose(info: dict) -> tuple[float, float, float]:
    """env の info から、水平面の位置 (x, z) と向き（+z が 0 で +x へ向かって増える、ラジアン）。"""
    x, _, z = info["agent_xyz"]
    _, yaw_deg, _ = info["agent_rotation"]
    return x, z, math.radians(yaw_deg)


def relative_pose(
    initial: tuple[float, float, float], current: tuple[float, float, float], position_scale: float
) -> np.ndarray:
    """``initial`` の姿勢から見た ``current`` の姿勢 (POSE_DIM,)。相対位置は始めの向きの前方と右方向の成分を
    ``position_scale`` で割ったもの、相対向きは sin と cos。"""
    x0, z0, yaw0 = initial
    x, z, yaw = current
    dx, dz = x - x0, z - z0
    forward = dx * math.sin(yaw0) + dz * math.cos(yaw0)
    right = dx * math.cos(yaw0) - dz * math.sin(yaw0)
    dyaw = yaw - yaw0
    return np.array(
        [forward / position_scale, right / position_scale, math.sin(dyaw), math.cos(dyaw)],
        dtype=np.float32,
    )


def pose_config(args: DictConfig) -> dict:
    """config の pose_aux* から、ネットワークの cfg に入れる値。"""
    return {
        "pose_aux": bool(args.pose_aux),
        "pose_aux_lr": float(args.pose_aux_lr),
        "pose_aux_position_scale": float(args.pose_aux_position_scale),
    }


def init_pose_head(key: jax.Array, state_dim: int, hidden_dim: int) -> dict:
    """状態 (B, state_dim) から相対姿勢 (B, POSE_DIM) を回帰する MLP。"""
    return heads.init_mlp(key, state_dim, hidden_dim, 1, POSE_DIM)


def init_pose_optimizer(params: dict) -> dict:
    return nn.init_streaming_optimizer({k: params[k] for k in POSE_AUX_KEYS})


def pose_grads(
    params: dict, state_fn: Callable[[dict], jax.Array], target: jax.Array, cfg: dict
) -> tuple[dict, dict]:
    """エンコーダのパラメータから状態 (1, state_dim) を作る ``state_fn`` で、教師 ``target`` (POSE_DIM,) を回帰する
    2 乗誤差の、POSE_AUX_KEYS のパラメータについての勾配と、記録する値。"""

    def loss_fn(sub):
        error = heads.mlp(sub["pose"], state_fn(sub["encoder"]))[0] - target
        position_error = jnp.sqrt(jnp.sum(error[:2] ** 2)) * cfg["pose_aux_position_scale"]
        return jnp.mean(error**2), position_error

    (loss, position_error), grads = jax.value_and_grad(loss_fn, has_aux=True)(
        {k: params[k] for k in POSE_AUX_KEYS}
    )
    info = {
        "pose_loss": loss,
        # 相対位置の誤差の距離（元の長さ）
        "pose_position_error": position_error,
        # 自明な予測と比べるための教師の値
        **{f"pose_target_{i}": target[i] for i in range(POSE_DIM)},
    }
    return grads, info


def apply_pose_grads(params: dict, grads: dict, opt_state: dict, cfg: dict) -> tuple[dict, dict]:
    """``pose_grads`` の勾配で POSE_AUX_KEYS のパラメータを 1 回更新した ``params`` と、最適化器の状態。"""
    updated, opt_state = nn.streaming_update(
        {k: params[k] for k in POSE_AUX_KEYS},
        jax.tree.map(jnp.negative, grads),
        opt_state,
        1.0,
        cfg["pose_aux_lr"],
        0.0,
        cfg["optimizer_retention"],
        True,
    )
    return {**params, **updated}, opt_state
