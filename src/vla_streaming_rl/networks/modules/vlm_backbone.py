# SPDX-License-Identifier: MIT
import torch
from torch import nn
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)


def load_model(
    model_id: str, load_in_4bit: bool, device: torch.device
) -> tuple[nn.Module, AutoProcessor]:
    """Load Qwen3.5 model and processor."""

    bnb_config = None
    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        quantization_config=bnb_config,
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
