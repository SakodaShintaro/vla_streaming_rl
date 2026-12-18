# SPDX-License-Identifier: MIT
"""凍結した Qwen3.5 に観測を読ませるエンコーダ。

VLM はステップごとの指示の文・前の行動・報酬・スカラーの観測（global_step を除く）の文と画像を、1 本の流れとして
読む。full attention の層の KV は直近 ``stream_window_tokens`` 個のトークンの分だけ残す。GDN の層の状態はエピソードの間ずっと持ち越す。KV の持ち方と
詰め物は qwen.py の説明を参照。
"""

from itertools import cycle

import jax
import jax.numpy as jnp
import numpy as np
from transformers import AutoTokenizer

from vla_streaming_rl.jax_vla import qwen
from vla_streaming_rl.scalar_obs import SCALAR_OBS_NAMES, STATE_SCALAR_INDICES

# VLM のチャットテンプレートの書式
IM_START = "<|im_start|>"
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"


def step_text_items(
    scalar_obs: np.ndarray, prev_action: np.ndarray, reward: float
) -> list[tuple[str, str]]:
    """ステップの文の項目ごとの (名前, 書いた文字列)。文はこれを ", " でつないだもの。"""
    return [
        (
            "previous_action",
            "previous_action: [" + ", ".join(f"{value:.2f}" for value in prev_action) + "]",
        ),
        ("reward", f"reward: {reward:.4f}"),
    ] + [
        (SCALAR_OBS_NAMES[index], f"{SCALAR_OBS_NAMES[index]}: {scalar_obs[index]:.2f}")
        for index in STATE_SCALAR_INDICES
    ]


def pad_length(length: int) -> int:
    """詰め物をした長さ（chunked delta rule のチャンクの倍数）。"""
    return -(-length // qwen.CHUNK) * qwen.CHUNK


class StreamEncoder:
    """観測の画像と文を流れに積んで読み、ヘッドが読む層の画像のトークンの活性を返す。

    ``lora_start`` が None でなければ（LoRA 付きの層を使うとき）、凍結した層は ``lora_start`` の
    手前までで、その層の入力（このステップの全トークン）を返す。そうでなければ hidden_states の
    ``[image_layer_start, image_layer_stop)`` での画像のトークンの活性の平均を返す。
    ``lora_vision`` なら（ビジョンタワーにも LoRA を付けるとき。``lora_start`` は 0）、凍結した
    ビジョンタワーは読まず、画像のトークンの位置を 0 にした埋め込みと、ビジョンタワーに入れるパッチを返す。
    """

    def __init__(
        self,
        model_id: str,
        image_shapes: list[tuple[int, ...]],
        image_layer_start: int,
        image_layer_stop: int,
        lora_start: int | None,
        lora_vision: bool,
        stream_window_tokens: int,
    ) -> None:
        config = qwen.load_config(model_id)
        self.text_config = config["text_config"]
        self.vision_config = config["vision_config"]
        num_text_layers = self.text_config["num_hidden_layers"]
        # hidden_states の最後（num_text_layers 番目）は最後のノルムを掛けたものなので使わない
        assert 0 <= image_layer_start < image_layer_stop <= num_text_layers, (
            image_layer_start,
            image_layer_stop,
        )
        self.image_layers = (image_layer_start, image_layer_stop)
        self.lora_start = lora_start
        assert not lora_vision or lora_start == 0, (lora_vision, lora_start)
        self.lora_vision = lora_vision
        # 読む凍結した層の数。重みは LoRA 付きの層の元の重みにも使うので、ヘッドが読む層の手前まで読み込む
        self.num_layers = lora_start if lora_start is not None else image_layer_stop - 1
        self.weights = qwen.load_weights(model_id, image_layer_stop - 1)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.image_pad_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        assert stream_window_tokens >= 1, stream_window_tokens
        # full attention の層の KV のスロットの数。直近のトークンを順に書くリング
        self.capacity = stream_window_tokens

        # 観測の画像ごとのパッチの格子。プロセッサと同じく smart_resize の大きさに変えてから切る。
        # 行列で大きさを変えるので、画像はすべて同じ大きさにする
        assert len(set(image_shapes)) == 1, image_shapes
        preprocessor = qwen.load_preprocessor_config(model_id)
        patch = self.vision_config["patch_size"]
        merge = self.vision_config["spatial_merge_size"]
        channels, height, width = image_shapes[0]
        assert channels == 3, image_shapes
        resized_h, resized_w = qwen.smart_resize(
            height,
            width,
            patch * merge,
            preprocessor["size"]["shortest_edge"],
            preprocessor["size"]["longest_edge"],
        )
        self.resize_h = jnp.asarray(qwen.resize_matrix(height, resized_h))
        self.resize_w = jnp.asarray(qwen.resize_matrix(width, resized_w))
        self.grid_hw = [(resized_h // patch, resized_w // patch)] * len(image_shapes)
        self.image_token_counts = [h * w // merge**2 for h, w in self.grid_hw]
        self.num_positions = sum(self.image_token_counts)
        self.hidden_size = self.text_config["hidden_size"]
        self.vision_tables = qwen.vision_tables(self.grid_hw, self.vision_config)

        num_heads = self.vision_config["num_heads"]
        vision_config = self.vision_config
        self._patchify = jax.jit(
            lambda resize_h, resize_w, images: qwen.patchify(
                images, resize_h, resize_w, vision_config
            )
        )
        self._vision = jax.jit(
            lambda vw, tables, resize_h, resize_w, images: qwen.vision_forward(
                vw, tables, qwen.patchify(images, resize_h, resize_w, vision_config), num_heads
            )
        )
        text_config = self.text_config
        num_layers = self.num_layers
        a, b = self.image_layers

        def read(
            tw,
            state,
            ids,
            image_index,
            image_tokens,
            valid,
            length,
            cos,
            sin,
            write_index,
            key_valid,
        ):
            hidden, new_state = qwen.text_forward(
                tw,
                state,
                ids,
                image_index,
                image_tokens,
                valid,
                length,
                cos,
                sin,
                write_index,
                key_valid,
                num_layers,
                text_config,
            )
            if lora_start is not None:
                return hidden[lora_start].astype(jnp.float32), new_state
            image_rows = [h[image_index].astype(jnp.float32) for h in hidden[a:b]]
            return sum(image_rows) / len(image_rows), new_state

        # 状態（KV のスロットを含む）はその場で書き換えるので donate する
        self._read = jax.jit(read, donate_argnums=(1,))
        self._reset_stream()

    def vision(self, images: np.ndarray) -> jax.Array:
        """[0, 1] の画像 (n, 3, H, W) の、言語モデルに入れる画像のトークン (num_positions, hidden_size)。"""
        return self._vision(
            self.weights["vision"],
            self.vision_tables,
            self.resize_h,
            self.resize_w,
            jnp.asarray(images, dtype=jnp.float32),
        )

    def patches(self, images: np.ndarray) -> jax.Array:
        """[0, 1] の画像 (n, 3, H, W) の、ビジョンタワーに入れるパッチ。"""
        return self._patchify(self.resize_h, self.resize_w, jnp.asarray(images, dtype=jnp.float32))

    def _reset_stream(self) -> None:
        """エピソードの流れを空にする。"""
        self.state = qwen.init_stream_state(
            self.weights["text"], self.num_layers, self.text_config, self.capacity
        )
        self.next_position = 0
        # これまでに KV に書いたトークンの数
        self.tokens_written = 0

    def _step_text(self, scalar_obs: np.ndarray, prev_action: np.ndarray, reward: float) -> str:
        scalars = ", ".join(item for _, item in step_text_items(scalar_obs, prev_action, reward))
        return f"{scalars}\n{IMAGE_PLACEHOLDER * len(self.grid_hw)}"

    def _step_ids(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """文のトークン列の <|image_pad|> を画像のトークンの数だけ並べたものと、画像のトークンか。"""
        ids = self.tokenizer(text)["input_ids"]
        out, image = [], []
        # 読み直すときは複数のステップの画像が並ぶので、ステップの中の画像の並びを繰り返す
        image_count = cycle(self.image_token_counts)
        for token in ids:
            if token == self.image_pad_id:
                n = next(image_count)
                out += [token] * n
                image += [True] * n
            else:
                out.append(token)
                image.append(False)
        return np.asarray(out, dtype=np.int32), np.asarray(image)

    def _positions(self, image: np.ndarray, start: int) -> np.ndarray:
        """M-RoPE の位置 (L, 3)。get_rope_index と同じで、文のトークンは順に、画像のトークンは
        (開始位置, 開始位置 + 行, 開始位置 + 列) で、画像の後は開始位置 + max(行数, 列数) から続ける。"""
        merge = self.vision_config["spatial_merge_size"]
        positions = []
        current = 0
        index = 0
        grids = cycle(self.grid_hw)
        while index < len(image):
            if image[index]:
                gh, gw = next(grids)
                gh, gw = gh // merge, gw // merge
                rows, cols = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
                block = np.stack(
                    [np.full(gh * gw, current), current + rows.ravel(), current + cols.ravel()], 1
                )
                positions.append(block)
                current += max(gh, gw)
                index += gh * gw
            else:
                positions.append(np.full((1, 3), current))
                current += 1
                index += 1
        return np.concatenate(positions) + start

    def _call(
        self,
        ids: np.ndarray,
        image: np.ndarray,
        image_tokens: jax.Array,
        positions: np.ndarray,
        write_slots: np.ndarray,
        key_valid: np.ndarray,
    ) -> tuple[jax.Array, dict]:
        """凍結した層を読んだ出力と、LoRA 付きの full attention の層が読む RoPE の cos、sin と KV を書く
        スロットと生きているスロット。"""
        length = len(ids)
        L = pad_length(length)
        pad = L - length
        cos, sin = qwen.text_rope_tables(positions, self.text_config)
        rot = cos.shape[-1]
        stream = {
            "cos": jnp.asarray(
                np.concatenate([cos, np.ones((pad, rot), np.float32)]), dtype=jnp.bfloat16
            ),
            "sin": jnp.asarray(
                np.concatenate([sin, np.zeros((pad, rot), np.float32)]), dtype=jnp.bfloat16
            ),
            # 詰め物はスロットの外（capacity）に書き、捨てる
            "write_index": jnp.asarray(
                np.concatenate([write_slots, np.full(pad, self.capacity)]).astype(np.int32)
            ),
            "key_valid": jnp.asarray(key_valid),
        }
        out, self.state = self._read(
            self.weights["text"],
            self.state,
            jnp.asarray(np.concatenate([ids, np.zeros(pad, np.int32)])),
            jnp.asarray(np.nonzero(image)[0].astype(np.int32)),
            image_tokens,
            jnp.asarray(np.arange(L) < length),
            jnp.asarray(length, dtype=jnp.int32),
            stream["cos"],
            stream["sin"],
            stream["write_index"],
            stream["key_valid"],
        )
        return out, stream

    def represent(
        self,
        images: list[np.ndarray],
        scalar_obs: np.ndarray,
        prev_action: np.ndarray,
        reward: float,
        instruction: str,
        reset_state: bool,
    ) -> tuple[jax.Array, np.ndarray, int, dict, jax.Array]:
        """[0, 1] の画像 (3, H, W) の並びと文を流れに積んで読む。``instruction`` はこのステップの文の前に
        そのまま付ける。``lora_start`` がなければ画像のトークンの表現 (num_positions, hidden_size)、あれば
        LoRA 付きの最も下の層の入力 (L, hidden_size)（L は詰め物をした長さ）を返す。あわせて詰め物つきの
        列での画像のトークンの位置、このステップの詰め物でないトークンの数、LoRA 付きの full attention の
        層が読むもの（``_call`` を参照）、``lora_vision`` ならビジョンタワーに入れるパッチ（そうでなければ
        幅 0 の配列）を返す。"""
        assert len(images) == len(self.grid_hw), (len(images), len(self.grid_hw))
        if reset_state:
            self._reset_stream()
        ids, image = self._step_ids(instruction + self._step_text(scalar_obs, prev_action, reward))
        length = len(ids)
        assert length <= self.capacity, (length, self.capacity)
        positions = self._positions(image, self.next_position)
        self.next_position = int(positions.max()) + 1
        if self.lora_vision:
            # 画像のトークンは LoRA 付きのビジョンタワーで作って、LoRA 付きの層の入力に入れる
            patches = self.patches(np.stack(images))
            image_tokens = jnp.zeros((self.num_positions, self.hidden_size), jnp.bfloat16)
        else:
            patches = jnp.zeros((0,))
            image_tokens = self.vision(np.stack(images))
        # 直前までの stream_window_tokens 個のトークンを読んでから、最も古いものの上にこのステップの分を書く
        ring = (self.tokens_written + np.arange(length)) % self.capacity
        key_valid = np.arange(self.capacity) < self.tokens_written
        out, stream = self._call(ids, image, image_tokens, positions, ring, key_valid)
        self.tokens_written += length
        return out, np.nonzero(image)[0], length, stream, patches
