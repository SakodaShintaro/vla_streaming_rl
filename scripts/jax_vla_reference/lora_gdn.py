# SPDX-License-Identifier: MIT
"""ステップをまたぐ記憶を持つ、Qwen3.5 の GDN の層1つ。

LoRA は streaming の更新で、1ステップ分の逆伝播だけで学習する。元の重みは、事前学習の
ものなら凍結し、``train_base`` ならリプレイの窓の BPTT で学習する。

層の計算（transformers の Qwen3_5DecoderLayer と同じ）::

    h      = zc_rms(x, w_in)                                  rms(x) * (1 + w)
    qkv    = SiLU(causal_depthwise_conv(W_qkv h))             直近 conv_size トークンの畳み込み
    q, k   = l2norm(q), l2norm(k);  q = q / sqrt(d_k)
    beta   = sigmoid(W_b h);  alpha = exp(-exp(A_log) * softplus(W_a h + dt_bias))
    S_t    = alpha (I - beta k k^T) S_{t-1} + beta k v^T,   o = S_t^T q
    y      = W_out( rms(o) * w_norm * SiLU(W_z h) )
    x      = x + y
    x      = x + W_down( SiLU(W_gate zc_rms(x, w_post)) * W_up zc_rms(x, w_post) )
"""

import torch
import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from torch import nn

# LoRA を付ける射影（層のすべての線形写像）
LORA_TARGETS = ("q", "k", "v", "z", "a", "b", "out", "gate", "up", "down")
# 再帰状態 S に直接入る射影。A を凍結し（LoRA-FA）、B だけを学習する
RECURRENT_TARGETS = ("k", "v", "a", "b")


def zc_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3.5 の層の、0 を中心にした RMSNorm: rms(x) * (1 + weight)。"""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + weight)


def l2norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


class LoRAGDNLayer(nn.Module):
    """GDN の層に LoRA を付け、再帰状態をステップをまたいで持ち越す層。

    ``forward`` は1ステップ分のトークンを、前のステップから持ち越した再帰状態 S と、畳み込みが
    読む直前のトークンの正規化した入力から読む。

    ``streaming`` なら、学習するのは LoRA だけで、元の重みと前の状態の勾配は切る。

    ``streaming`` でなければ（リプレイ）、LoRA の勾配を切り、元の重み（``train_base`` なら）と
    前の状態に勾配を流して、窓のステップをまたいで BPTT する。
    """

    def __init__(
        self,
        hf_layer: nn.Module,
        lora_targets: tuple[str, ...],
        lora_rank: int,
        lora_alpha: float,
        train_base: bool,
    ) -> None:
        super().__init__()
        attention = hf_layer.linear_attn
        assert attention.num_k_heads == attention.num_v_heads
        self.num_heads = attention.num_v_heads
        self.key_dim = attention.head_k_dim
        self.value_dim = attention.head_v_dim
        self.conv_size = attention.conv_kernel_size
        self.eps = attention.layer_norm_epsilon
        self.hidden_size = attention.hidden_size
        # 元の重みは float32。train_base でなければ凍結したバッファで、VLM から毎回写すので
        # 保存しない。train_base なら学習するパラメータ
        base = {
            "input_norm": hf_layer.input_layernorm.weight,
            "qkv": attention.in_proj_qkv.weight,
            "conv": attention.conv1d.weight,  # (C, 1, conv_size)。最後の列が今のトークンに掛かる
            "z": attention.in_proj_z.weight,
            "a": attention.in_proj_a.weight,
            "b": attention.in_proj_b.weight,
            "A_log": attention.A_log,
            "dt_bias": attention.dt_bias,
            "out_norm": attention.norm.weight,
            "out": attention.out_proj.weight,
            "post_norm": hf_layer.post_attention_layernorm.weight,
            "gate": hf_layer.mlp.gate_proj.weight,
            "up": hf_layer.mlp.up_proj.weight,
            "down": hf_layer.mlp.down_proj.weight,
        }
        for name, weight in base.items():
            if train_base:
                self.register_parameter(f"w_{name}", nn.Parameter(weight.detach().float().clone()))
            else:
                self.register_buffer(f"w_{name}", weight.detach().float().clone(), persistent=False)
        self.train_base = train_base
        # forward が streaming で読んでいるか。勾配をどこで切るかを決める
        self.streaming = False
        H, dk, dv = self.num_heads, self.key_dim, self.value_dim
        self.qkv_split = [H * dk, H * dk, H * dv]
        device = self.w_qkv.device
        # LoRA: delta W = (alpha / rank) B A。A は一様乱数、B は 0 で始め、学習の始めは凍結した層と同じ
        assert set(lora_targets) <= set(LORA_TARGETS), lora_targets
        self.lora_targets = lora_targets
        self.lora_rank = lora_rank
        self.lora_scale = lora_alpha / lora_rank
        q_weight, k_weight, v_weight = torch.split(self.w_qkv.detach(), self.qkv_split, dim=0)
        target_weights = {
            "q": q_weight,
            "k": k_weight,
            "v": v_weight,
            "z": self.w_z,
            "a": self.w_a,
            "b": self.w_b,
            "out": self.w_out,
            "gate": self.w_gate,
            "up": self.w_up,
            "down": self.w_down,
        }
        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        for target in lora_targets:
            out_features, in_features = target_weights[target].shape
            bound = in_features**-0.5
            A = torch.empty(lora_rank, in_features, device=device).uniform_(-bound, bound)
            if target in RECURRENT_TARGETS:
                self.register_buffer(f"lora_A_frozen_{target}", A)
            else:
                self.lora_A[target] = nn.Parameter(A)
            self.lora_B[target] = nn.Parameter(torch.zeros(out_features, lora_rank, device=device))

    def recurrent_size(self) -> int:
        """持ち越す状態の大きさ。S と、畳み込みが読む直前の conv_size - 1 トークンの正規化した入力。"""
        return (
            self.num_heads * self.key_dim * self.value_dim + (self.conv_size - 1) * self.hidden_size
        )

    def lora_A_weight(self, target: str) -> torch.Tensor:
        if target in RECURRENT_TARGETS:
            return self.get_buffer(f"lora_A_frozen_{target}")
        return self._lora(self.lora_A[target])

    def lora_B_weight(self, target: str) -> torch.Tensor:
        return self._lora(self.lora_B[target])

    def _lora(self, weight: torch.Tensor) -> torch.Tensor:
        """streaming なら LoRA の重みの複製を読む。計算グラフは複製を保存するので、次のティックで
        backward する前に optimizer が重みをその場で更新しても使える（勾配は1回前の重みで評価した
        もの）。リプレイなら LoRA は学習しないので勾配を切る。"""
        return weight.clone() if self.streaming else weight.detach()

    def _base(self, weight: torch.Tensor) -> torch.Tensor:
        """元の重み。streaming なら学習しないので勾配を切る。``train_base`` なら元の重みはリプレイの
        更新でその場で変わるので、LoRA と同じ理由で複製を読む。"""
        if not self.streaming:
            return weight
        return weight.detach().clone() if self.train_base else weight.detach()

    def _cut(self, x: torch.Tensor) -> torch.Tensor:
        """前のステップから持ち越す量。streaming なら勾配を切り、リプレイなら BPTT で流す。"""
        return x.detach() if self.streaming else x

    def _proj(self, target: str, weight: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """凍結した線形写像に、LoRA があればその差分を足したもの。"""
        y = F.linear(x, weight)
        if target in self.lora_targets:
            y = y + self.lora_scale * F.linear(
                F.linear(x, self.lora_A_weight(target)), self.lora_B_weight(target)
            )
        return y

    def _project(
        self, x: torch.Tensor, valid: torch.Tensor, h_prev: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """1ステップ分の入力 x (B, L, D) から、再帰に入る量と出力のゲートを作る。``valid`` (B, L)
        の詰め物のトークンでは状態を変えない（alpha = 1、beta = 0）。h_prev は直前の
        conv_size - 1 トークンの正規化した入力 (B, conv_size - 1, D)。"""
        B, L, _ = x.shape
        H, dk, dv = self.num_heads, self.key_dim, self.value_dim
        h = zc_rms_norm(x, self._base(self.w_input_norm), self.eps)
        # 直前のステップの入力に続けて、このステップの入力を畳み込む
        h_all = torch.cat([self._cut(h_prev), h], dim=1)  # (B, cs - 1 + L, D)
        q_weight, k_weight, v_weight = torch.split(self._base(self.w_qkv), self.qkv_split, dim=0)
        qkv_pre = torch.cat(
            [
                self._proj("q", q_weight, h_all),
                self._proj("k", k_weight, h_all),
                self._proj("v", v_weight, h_all),
            ],
            dim=-1,
        )
        conv = F.conv1d(qkv_pre.transpose(1, 2), self._base(self.w_conv), groups=qkv_pre.shape[-1])
        conv = conv.transpose(1, 2)  # (B, L, C)、SiLU の前
        q, k, v = torch.split(F.silu(conv), self.qkv_split, dim=-1)
        beta = torch.sigmoid(self._proj("b", self._base(self.w_b), h))
        a_pre = self._proj("a", self._base(self.w_a), h) + self._base(self.w_dt_bias)
        log_alpha = -torch.exp(self._base(self.w_A_log)) * F.softplus(a_pre)
        return {
            "h_all": h_all,
            "conv": conv,
            "q": l2norm(q.view(B, L, H, dk), 1e-6) * dk**-0.5,
            "k": l2norm(k.view(B, L, H, dk), 1e-6),
            "v": v.view(B, L, H, dv),
            "log_alpha": torch.where(valid[..., None], log_alpha, torch.zeros_like(log_alpha)),
            "beta": torch.where(valid[..., None], beta, torch.zeros_like(beta)),
            "a_pre": a_pre,
            "z": self._proj("z", self._base(self.w_z), h).view(B, L, H, dv),
        }

    def _output(self, x: torch.Tensor, o: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """再帰の出力 o (B, L, H, d_v) をゲートして射影し、残差と MLP を通した層の出力 (B, L, D)。"""
        o = (
            o
            * torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            * self._base(self.w_out_norm)
        )
        o = o * F.silu(z)
        y = x + self._proj("out", self._base(self.w_out), o.flatten(2))
        post = zc_rms_norm(y, self._base(self.w_post_norm), self.eps)
        mlp = F.silu(self._proj("gate", self._base(self.w_gate), post)) * self._proj(
            "up", self._base(self.w_up), post
        )
        return y + self._proj("down", self._base(self.w_down), mlp)

    def _last_inputs(self, h_all: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """次のステップの畳み込みが読む、最後の conv_size - 1 トークンの正規化した入力。"""
        last = lengths[:, None] + torch.arange(self.conv_size - 1, device=h_all.device)
        return self._cut(torch.gather(h_all, 1, last[..., None].expand(-1, -1, h_all.shape[-1])))

    def forward(
        self,
        x: torch.Tensor,
        valid: torch.Tensor,
        S_prev: torch.Tensor,
        h_prev: torch.Tensor,
        streaming: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """1ステップ分のトークンの層の入力 x (B, L, D) を、fla の chunk カーネルでまとめて読む。
        ``valid`` (B, L) は詰め物でないトークンで、各行の先頭に詰めてある。前の状態は
        S_prev (B, H, d_k, d_v) と、直前の conv_size - 1 トークンの正規化した入力
        h_prev (B, conv_size - 1, D)。``streaming`` はクラスの説明を参照。

        層の出力 (B, L, D) と、次の S と h を返す。"""
        B, L, _ = x.shape
        self.streaming = streaming
        lengths = valid.sum(dim=1)
        S = self._cut(S_prev)

        p = self._project(x, valid, h_prev)
        o, S_next = chunk_gated_delta_rule(
            p["q"],
            p["k"],
            p["v"],
            p["log_alpha"],
            p["beta"],
            scale=1.0,
            initial_state=S,
            output_final_state=True,
        )
        y = self._output(x, o, p["z"])

        return y, self._cut(S_next), self._last_inputs(p["h_all"], lengths)
