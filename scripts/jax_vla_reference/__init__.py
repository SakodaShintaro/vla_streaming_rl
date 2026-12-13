# SPDX-License-Identifier: MIT
"""scripts/check_jax_vla.py が JAX の VLA（src/vla_streaming_rl/jax_vla）と比べる、PyTorch の参照実装。

学習や推論には使わない。エンコーダ（凍結した VLM の読み方と、表現から状態を作る計算）、方策・価値・予測の
ヘッド、LoRA 付きの GDN の層の、照合の基準。"""
