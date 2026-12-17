# SPDX-License-Identifier: MIT
"""凍結した TAESD（diffusers の ``AutoencoderTiny``）。エンコーダは動画予測の補助の損失の目標にする潜在を作り、
デコーダは予測した潜在を画像に戻して描画のパネルに出す。

diffusers の ``EncoderTiny`` と同じ層の並び: 最初の 3x3 の畳み込みのあとに ``AutoencoderTinyBlock`` を並べ、
段ごとに stride 2 のバイアスのない畳み込みで半分にし、最後の 3x3 の畳み込みで潜在のチャネルにする。
``DecoderTiny`` は潜在を tanh(x / 3) * 3 で抑えてから、3x3 の畳み込みと ReLU、段ごとにブロックを並べて
最近傍で 2 倍にしてバイアスのない畳み込み、最後の段はブロックのあとバイアスつきの畳み込みで RGB にする。
ブロックは conv-ReLU-conv-ReLU-conv に恒等の skip を足して ReLU を掛ける（入出力の幅は同じ）。
画像は [0, 1] で、潜在は空間を 1/8 にした (latent_channels, H/8, W/8)。
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
from huggingface_hub import snapshot_download
from safetensors import safe_open


def load_config(model_id: str) -> dict:
    path = snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"])
    with open(f"{path}/config.json") as f:
        return json.load(f)


def load_weights(model_id: str, config: dict) -> tuple[list[dict], list[dict]]:
    """エンコーダとデコーダの層ごとの重み。各要素は {"kind": "conv" | "plain_conv" | "down" | "up" | "relu" | "block", ...}
    の辞書で、配列は fp32。"""
    assert config["_class_name"] == "AutoencoderTiny", config["_class_name"]
    assert config["act_fn"] == "relu", config["act_fn"]
    assert config["upsample_fn"] == "nearest", config["upsample_fn"]
    assert config["upsampling_scaling_factor"] == 2, config["upsampling_scaling_factor"]
    # ブロックは入出力の幅が同じとき skip が恒等になる。段の幅がすべて同じ構成だけを扱う
    for name in ("encoder_block_out_channels", "decoder_block_out_channels"):
        assert len(set(config[name])) == 1, config[name]
    path = snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"])
    with safe_open(f"{path}/diffusion_pytorch_model.safetensors", "numpy") as s:

        def reader(prefix: str):
            def get(name: str) -> jax.Array:
                return jnp.asarray(s.get_tensor(f"{prefix}.layers.{name}"), dtype=jnp.float32)

            def conv_layer(index: int) -> dict:
                return {"kind": "conv", "w": get(f"{index}.weight"), "b": get(f"{index}.bias")}

            def block_layer(index: int) -> dict:
                convs = [
                    {"w": get(f"{index}.conv.{i}.weight"), "b": get(f"{index}.conv.{i}.bias")}
                    for i in (0, 2, 4)
                ]
                return {"kind": "block", "convs": convs}

            return get, conv_layer, block_layer

        # エンコーダ
        get, conv_layer, block_layer = reader("encoder")
        encoder = []
        index = 0
        for stage, num_blocks in enumerate(config["num_encoder_blocks"]):
            if stage == 0:
                encoder.append(conv_layer(index))
            else:
                encoder.append({"kind": "down", "w": get(f"{index}.weight")})
            index += 1
            for _ in range(num_blocks):
                encoder.append(block_layer(index))
                index += 1
        encoder.append(conv_layer(index))

        # デコーダ（Sequential の番号は ReLU と Upsample の分も進む）
        get, conv_layer, block_layer = reader("decoder")
        decoder = [conv_layer(0), {"kind": "relu"}]
        index = 2
        num_stages = len(config["num_decoder_blocks"])
        for stage, num_blocks in enumerate(config["num_decoder_blocks"]):
            for _ in range(num_blocks):
                decoder.append(block_layer(index))
                index += 1
            if stage < num_stages - 1:
                decoder.append({"kind": "up"})
                index += 1
                decoder.append({"kind": "plain_conv", "w": get(f"{index}.weight")})
            else:
                decoder.append(conv_layer(index))
            index += 1
    return encoder, decoder


def conv(x: jax.Array, w: jax.Array, stride: int) -> jax.Array:
    """3x3 で詰め物 1 の畳み込み。x は (N, C, H, W)、w は (out, in, 3, 3)。"""
    return jax.lax.conv_general_dilated(
        x, w, (stride, stride), ((1, 1), (1, 1)), dimension_numbers=("NCHW", "OIHW", "NCHW")
    )


def conv_bias(x: jax.Array, p: dict) -> jax.Array:
    return conv(x, p["w"], 1) + p["b"][None, :, None, None]


def layers_forward(layers: list[dict], x: jax.Array) -> jax.Array:
    for layer in layers:
        if layer["kind"] == "conv":
            x = conv_bias(x, layer)
        elif layer["kind"] == "down":
            x = conv(x, layer["w"], 2)
        elif layer["kind"] == "plain_conv":
            # バイアスのない stride 1 の畳み込み
            x = conv(x, layer["w"], 1)
        elif layer["kind"] == "up":
            x = jnp.repeat(jnp.repeat(x, 2, axis=2), 2, axis=3)
        elif layer["kind"] == "relu":
            x = jax.nn.relu(x)
        elif layer["kind"] == "block":
            c0, c1, c2 = layer["convs"]
            h = jax.nn.relu(conv_bias(x, c0))
            h = jax.nn.relu(conv_bias(h, c1))
            x = jax.nn.relu(conv_bias(h, c2) + x)
        else:
            assert False, layer["kind"]
    return x


def split_kinds(layers: list[dict]) -> tuple[list[str], list[dict]]:
    """jit に渡せるように、層の種類（静的）と配列（動的）に分ける。"""
    kinds = [layer["kind"] for layer in layers]
    arrays = [{k: v for k, v in layer.items() if k != "kind"} for layer in layers]
    return kinds, arrays


def join_kinds(kinds: list[str], arrays: list[dict]) -> list[dict]:
    return [{"kind": kind, **w} for kind, w in zip(kinds, arrays, strict=True)]


class TAESD:
    """観測の画像を凍結した TAESD で潜在にし、潜在を画像に戻す。"""

    def __init__(self, model_id: str, image_shapes: list[tuple[int, ...]]) -> None:
        self.config = load_config(model_id)
        encoder, decoder = load_weights(model_id, self.config)
        encoder_kinds, self.encoder_weights = split_kinds(encoder)
        decoder_kinds, self.decoder_weights = split_kinds(decoder)
        assert len(set(image_shapes)) == 1, image_shapes
        channels, height, width = image_shapes[0]
        assert channels == 3, image_shapes
        self.image_shape = (channels, height, width)

        def encode(weights, images):
            return layers_forward(join_kinds(encoder_kinds, weights), images)

        def decode(weights, latents):
            x = jnp.tanh(latents / 3.0) * 3.0
            x = layers_forward(join_kinds(decoder_kinds, weights), x)
            # 潜在が奇数の大きさだと 8 倍で元の画像より大きくなるので、元の大きさに切る
            return jnp.clip(x[:, :, :height, :width], 0.0, 1.0)

        # jit していない形も残す（ほかの jit した関数の中で、重みを引数にして呼ぶため）
        self.decode_fn = decode
        self._encode = jax.jit(encode)
        self._decode = jax.jit(decode)
        dummy = np.zeros((len(image_shapes), 3, height, width), dtype=np.float32)
        self.latent_shape = tuple(int(n) for n in self.encode(dummy).shape)

    def encode(self, images: np.ndarray) -> jax.Array:
        """[0, 1] の画像 (n, 3, H, W) の潜在 (n, latent_channels, h, w)。"""
        return self._encode(self.encoder_weights, jnp.asarray(images, dtype=jnp.float32))

    def decode(self, latents: jax.Array) -> jax.Array:
        """潜在 (n, latent_channels, h, w) の [0, 1] の画像 (n, 3, H, W)。"""
        return self._decode(self.decoder_weights, jnp.asarray(latents, dtype=jnp.float32))
