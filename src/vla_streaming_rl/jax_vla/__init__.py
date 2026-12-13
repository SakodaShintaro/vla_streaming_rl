# SPDX-License-Identifier: MIT
"""JAX で実装した VLA のエージェント。PyTorch（環境のラッパーや報酬の倍率）と同じプロセスで動かすので、JAX が
GPU のメモリを最初にまとめて確保しないようにする（バックエンドを初期化する前に設定する必要がある）。"""

import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
