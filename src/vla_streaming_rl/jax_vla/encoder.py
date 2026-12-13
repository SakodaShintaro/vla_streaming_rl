# SPDX-License-Identifier: MIT
"""凍結した Qwen3.5 に観測を読ませるエンコーダ。

VLM は指示の文と、ステップごとの前の行動・報酬・スカラーの観測（global_step を除く）の文と画像を、1 本の
user ターンの流れとして読む。指示の文は sink として残し、full attention の層の KV は直近
``stream_window_steps`` ステップの分だけ残す。GDN の層の状態はエピソードの間ずっと持ち越す。KV の持ち方と
詰め物は qwen.py の説明を参照。
"""

from collections import deque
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

    ``lora_start`` が None でなければ（LoRA 付きの GDN の層を使うとき）、凍結した層は
    ``lora_start`` の手前までで、その層の入力（このステップの全トークン）を返す。そうでなければ
    hidden_states の ``[image_layer_start, image_layer_stop)`` での画像のトークンの活性の平均を返す。

    ``fresh_window_steps`` が 1 以上なら流れを積まず、毎ステップ、指示の文と直近 ``fresh_window_steps``
    ステップ分の文と画像を、空の状態から 1 回の順伝播で読み直す。GDN の層の再帰状態も持ち越さないので、
    VLM が見る履歴はこのステップ数で打ち切られる（``stream_window_steps`` は使わない）。
    ``load_in_4bit`` なら、線形写像の重みを 4 ビットに量子化して戻した値で読む。
    """

    def __init__(
        self,
        model_id: str,
        image_shapes: list[tuple[int, ...]],
        image_layer_start: int,
        image_layer_stop: int,
        lora_start: int | None,
        stream_window_steps: int,
        fresh_window_steps: int,
        max_step_tokens: int,
        max_prompt_tokens: int,
        load_in_4bit: bool,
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
        # 読む凍結した層の数。重みは LoRA 付きの層の元の重みにも使うので、ヘッドが読む層の手前まで読み込む
        self.num_layers = lora_start if lora_start is not None else image_layer_stop - 1
        self.weights = qwen.load_weights(model_id, image_layer_stop - 1, load_in_4bit)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.image_pad_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        assert stream_window_steps >= 0, stream_window_steps
        self.stream_window_steps = stream_window_steps
        assert fresh_window_steps >= 0, fresh_window_steps
        # 毎ステップ読み直すと再帰の状態を持ち越さないので、RTRL の LoRA とは併用しない
        assert not (lora_start is not None and fresh_window_steps > 0)
        self.fresh_window_steps = fresh_window_steps
        # 読み直す直近のステップごとの (文, 画像のトークン)。画像のトークンは画像だけで決まるので使い回す
        self.fresh_steps: deque[tuple[str, jax.Array]] = deque(maxlen=max(fresh_window_steps, 1))
        self.max_step_tokens = max_step_tokens
        self.max_prompt_tokens = max_prompt_tokens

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

        # KV のスロット: 指示の文の領域と、直近 stream_window_steps + 1 ステップ分のトークンのリング。
        # 読み直すときはリングにせず、読み直す全ステップのトークンを先頭から順に書く
        if fresh_window_steps > 0:
            self.ring_capacity = fresh_window_steps * max_step_tokens
        else:
            self.ring_capacity = (max(stream_window_steps, 1) + 1) * max_step_tokens
        self.capacity = max_prompt_tokens + self.ring_capacity

        num_heads = self.vision_config["num_heads"]
        vision_config = self.vision_config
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

    def _reset_stream(self) -> None:
        """エピソードの流れを空にする。"""
        self.state = qwen.init_stream_state(
            self.weights["text"], self.num_layers, self.text_config, self.capacity
        )
        self.next_position = 0
        self.prompt_len = 0
        self.ring_head = 0
        # 窓に残しているステップごとの (リングの先頭, 長さ)
        self.live_steps: deque[tuple[int, int]] = deque()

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
    ) -> jax.Array:
        length = len(ids)
        L = pad_length(length)
        pad = L - length
        cos, sin = qwen.text_rope_tables(positions, self.text_config)
        rot = cos.shape[-1]
        out, self.state = self._read(
            self.weights["text"],
            self.state,
            jnp.asarray(np.concatenate([ids, np.zeros(pad, np.int32)])),
            jnp.asarray(np.nonzero(image)[0].astype(np.int32)),
            image_tokens,
            jnp.asarray(np.arange(L) < length),
            jnp.asarray(length, dtype=jnp.int32),
            jnp.asarray(np.concatenate([cos, np.ones((pad, rot), np.float32)]), dtype=jnp.bfloat16),
            jnp.asarray(
                np.concatenate([sin, np.zeros((pad, rot), np.float32)]), dtype=jnp.bfloat16
            ),
            # 詰め物はスロットの外（capacity）に書き、捨てる
            jnp.asarray(
                np.concatenate([write_slots, np.full(pad, self.capacity)]).astype(np.int32)
            ),
            jnp.asarray(key_valid),
        )
        return out

    def _read_prompt(self, text: str) -> None:
        """流れの先頭で user ターンを開き、指示の文を読ませて KV の指示の文の領域に積む。"""
        ids = np.asarray(self.tokenizer(f"{IM_START}user\n{text}\n")["input_ids"], dtype=np.int32)
        assert len(ids) <= self.max_prompt_tokens, (len(ids), self.max_prompt_tokens)
        positions = np.repeat(np.arange(len(ids))[:, None], 3, axis=1)
        self._call(
            ids,
            np.zeros(len(ids), dtype=bool),
            jnp.zeros((0, self.hidden_size), jnp.bfloat16),
            positions,
            np.arange(len(ids)),
            np.zeros(self.capacity, dtype=bool),
        )
        self.prompt_len = len(ids)
        self.next_position = len(ids)

    def represent(
        self,
        images: list[np.ndarray],
        scalar_obs: np.ndarray,
        prev_action: np.ndarray,
        reward: float,
        text: str,
        reset_state: bool,
    ) -> tuple[jax.Array, np.ndarray, int]:
        """[0, 1] の画像 (3, H, W) の並びと文を流れに積んで読む。``lora_start`` がなければ画像の
        トークンの表現 (num_positions, hidden_size)、あれば LoRA 付きの最も下の層の入力 (L, hidden_size)
        （L は詰め物をした長さ）を返す。あわせて詰め物つきの列での画像のトークンの位置と、このステップの
        詰め物でないトークンの数を返す。"""
        assert len(images) == len(self.grid_hw), (len(images), len(self.grid_hw))
        if self.fresh_window_steps > 0:
            return self._represent_fresh(images, scalar_obs, prev_action, reward, text, reset_state)
        if reset_state or self.stream_window_steps == 0:
            self._reset_stream()
        if self.next_position == 0:
            self._read_prompt(text)
        ids, image = self._step_ids(self._step_text(scalar_obs, prev_action, reward))
        length = len(ids)
        assert length <= self.max_step_tokens, (length, self.max_step_tokens)
        positions = self._positions(image, self.next_position)
        self.next_position = int(positions.max()) + 1
        image_tokens = self.vision(np.stack(images))
        ring = (self.ring_head + np.arange(length)) % self.ring_capacity
        live = np.zeros(self.ring_capacity, dtype=bool)
        for start, n in self.live_steps:
            live[(start + np.arange(n)) % self.ring_capacity] = True
        # 書くスロットが窓に残しているステップのものと重ならないこと（max_step_tokens が足りない）
        assert not live[ring].any(), "KV ring overflow: raise max_step_tokens"
        key_valid = np.concatenate([np.arange(self.max_prompt_tokens) < self.prompt_len, live])
        out = self._call(
            ids, image, image_tokens, positions, self.max_prompt_tokens + ring, key_valid
        )
        self.live_steps.append((self.ring_head, length))
        self.ring_head = (self.ring_head + length) % self.ring_capacity
        if len(self.live_steps) > self.stream_window_steps:
            self.live_steps.popleft()
        return out, np.nonzero(image)[0], length

    def _represent_fresh(
        self,
        images: list[np.ndarray],
        scalar_obs: np.ndarray,
        prev_action: np.ndarray,
        reward: float,
        text: str,
        reset_state: bool,
    ) -> tuple[jax.Array, np.ndarray, int]:
        """指示の文と直近 ``fresh_window_steps`` ステップ分の文と画像を、空の状態から 1 回の順伝播で読み、
        最後のステップの画像のトークンの表現を返す。流れに 1 ステップずつ積んで読んだときと同じ並びの
        トークンになる。"""
        if reset_state:
            self.fresh_steps.clear()
        self.fresh_steps.append(
            (self._step_text(scalar_obs, prev_action, reward), self.vision(np.stack(images)))
        )
        ids, image = self._step_ids(
            f"{IM_START}user\n{text}\n" + "".join(step for step, _ in self.fresh_steps)
        )
        length = len(ids)
        assert length <= self.capacity, (length, self.capacity)
        self._reset_stream()
        out = self._call(
            ids,
            image,
            jnp.concatenate([tokens for _, tokens in self.fresh_steps]),
            self._positions(image, 0),
            np.arange(length),
            np.zeros(self.capacity, dtype=bool),
        )
        return (
            out[-self.num_positions :],
            np.nonzero(image)[0][-self.num_positions :],
            length,
        )
