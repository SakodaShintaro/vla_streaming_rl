#!/bin/bash
set -eux

# debug runs still create a Hydra run dir, so keep it out of results/
RESULT_DIR=/tmp/vla_streaming_rl_test

uv run python scripts/train.py exp_name=test debug=true result_dir=${RESULT_DIR} batch_size=2
uv run python scripts/train.py exp_name=test debug=true result_dir=${RESULT_DIR} batch_size=2 env=animalai vla.use_lora_gdn=true streaming_update=true
# 既定でない方策・価値・予測のヘッドと、VLM の読み直し
uv run python scripts/train.py exp_name=test debug=true result_dir=${RESULT_DIR} batch_size=2 policy_head=tanh value_head=mlp prediction_head=latent_td sparsity=0.5
uv run python scripts/train.py exp_name=test debug=true result_dir=${RESULT_DIR} batch_size=2 value_head=hyperspherical value_head.num_bins=51 vla.fresh_window_steps=2
