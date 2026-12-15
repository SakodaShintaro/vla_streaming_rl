# SPDX-License-Identifier: MIT
import torch
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor


def load_model(model_id: str, device: torch.device) -> tuple[nn.Module, AutoProcessor]:
    """Load Qwen3.5 model and processor."""

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=device,
        # transformers は既定で一部の層を Hub のカーネル（kernels-community/*）に差し替える。
        # それらは実行時に Hub から読み込まれ、uv.lock では版を固定できない（Hub 側で更新されると
        # 中身が変わる）。ストリーミングの 1 ステップも速くならなかったので、差し替えは止めて、
        # 手元の fla と transformers の torch の実装で計算する
        use_kernels=False,
    )
    processor = AutoProcessor.from_pretrained(model_id, device_map=device)

    return model, processor
