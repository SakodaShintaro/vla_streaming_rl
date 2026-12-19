# SPDX-License-Identifier: MIT
"""Lumine 2（arXiv:2612.02332）を学習なしでそのまま動かすエージェント。

Lumine 2 は 200 ms ごとに画面を1枚読み、その先 200 ms 分のマウスの移動と、33 ms ずつ6つに
区切ったキーの並びを文字列で返す。ここでは環境の ``ENV_STEPS_PER_TURN`` ステップを Lumine 2 の
1ターンとし、ターンの最初の観測だけを読ませて、返った操作を環境のステップごとの行動に分ける。

文脈は公式のサーバの SASH と同じ並びにする。システムプロンプトの後ろに、思考したターン（画像・
思考・操作）を新しい順に ``EPISODES_MAX`` 個まで残し、その後ろに直近の（画像・操作）のターンを
並べる。直近のターンはキャッシュの続きに積んでいき、思考が出たら捨てて、思考したターンまでを
読み直す。公式のサーバの推論エンジンは RTX 5090 と H100 でしか動かないので、transformers で読む。

Animal-AI は画面に何も表示しないので、観測の画像にはゲームの画面のような書き込みが足して
ある（wrappers.py の GameScreenWrapper）。ここでは観測をそのまま読ませ、何が書いてあるかを
システムプロンプトのゲームの説明に足す。``hud`` は上端の状態の行、``result_screen`` は
エピソードの終わりの画面の結果、``life_game`` は残りのライフが書いてあるとき。

``result_screen`` では終わりの画面で思考させ、成功したエピソードの最後の2つの思考したターンを、
次のエピソード以降も文脈の先頭に残す。失敗したエピソードの結果を読んだ思考は、次に成功するまで
``FAILURES_MAX`` 個まで残す。

lumine2_prompt.txt のうち **Current game** より前と **Operating mode** より後は、公式の
リポジトリ（LumineResearch/Lumine2、Apache License 2.0）の英語のプロンプトそのまま。
"""

import re
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from transformers import DynamicCache

from vla_streaming_rl.agents.step_result import StepResult
from vla_streaming_rl.render import overlay_caption
from vla_streaming_rl.vlm_backbone import load_model

USER_TURN = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n"
ASSISTANT_HEAD = "<|im_start|>assistant\n"
TURN_END = "<|im_end|>\n"

# 返答の書式。思考は省けて、操作はマウスの dx dy wheel の後ろにキーの区切りが1つから6つ並ぶ
REPLY_PATTERN = re.compile(
    r"(?:<\|thought_start\|>(?P<thought>.*?)<\|thought_end\|>)?"
    r"<\|action_start\|>\s*(?P<dx>-?\d+) -?\d+ -?\d+\s*"
    r"(?P<keys>(?:<\|action_sep\|>[^<]*){1,6})<\|action_end\|>",
    re.DOTALL,
)


class Lumine2Agent:
    # Lumine 2 の1ターン（200 ms）にあたる環境のステップ数。Animal-AI の1ステップは 0.1 秒
    ENV_STEPS_PER_TURN = 2
    # 1ターンの操作を分けるキーの区切りの数
    KEY_CHUNKS = 6
    # 残しておく思考したターンの数（公式の既定値）
    EPISODES_MAX = 15
    # そのうち、前のエピソードまでの分として残す数
    RESULTS_MAX = 8
    # 思考と操作の top-p（公式の既定値。温度はどちらも 1）
    THOUGHT_TOP_P = 0.95
    ACTION_TOP_P = 0.99
    MAX_NEW_TOKENS = 512
    # マウスの横の移動がこの量のとき、1ターンの間ずっと最大の速さで旋回する（20 度）。1カウントが
    # 0.05 度
    MOUSE_FULL_TURN = 400.0
    # 描画に足す、思考と返答を書く帯の幅
    PANEL_WIDTH_PX = 512
    # 以下の2つ組は（アリーナを1回ずつ進めるとき, ライフ制のとき）
    # 状態の行が書いてあるときに、システムプロンプトのゲームの説明に足す文
    STATUS_TIP = (
        "\nThe top of the screen shows the level number, {lives}your health and the number of "
        "food spheres you have eaten in this level. A sphere is eaten only when the FOOD number "
        "goes up. If it has not gone up, you have not touched the sphere yet: turn until the "
        "sphere is at the center of the screen and walk forward until FOOD goes up."
    )
    STATUS_LIVES = ("", "your lives, ")
    # 終わりの画面に結果が書いてあるときに、ゲームの説明に足す文
    RESULT_TIP = (
        "\nThe game is a series of levels, each in a different arena with new food. When a level "
        "ends, the screen shows LEVEL CLEARED or LEVEL FAILED, and the next level starts right "
        "away. LEVEL FAILED means that your health ran out before you ate enough food, or that "
        "you touched something red. When you see the result, think about what led to it and "
        "what to do differently in the next level.",
        "\nThe game is a series of levels, each in a different arena with new food. When a level "
        "ends, the screen shows LEVEL CLEARED or LEVEL FAILED. After LEVEL CLEARED the next "
        "level starts. After LEVEL FAILED you lose one life and the same level starts again "
        "from the beginning. When you lose your last life, the screen shows GAME OVER and the "
        "game starts again from level 1. LEVEL FAILED means that your health ran out before "
        "you ate enough food, or that you touched something red. When you see the result, "
        "think about what led to it and what to do differently when you play that level again.",
    )
    # 失敗が続いている間、結果を読んだ思考したターンをいくつまで残すか。別のアリーナでの失敗の
    # 後の思考は原因の取り違えが多く、ためていくと後のエピソードが悪くなったので、直前の1つだけ
    FAILURES_MAX = (1, 3)

    def __init__(
        self,
        *,
        action_space: gym.spaces.Box,
        model_id: str,
        force_thinking_turns: int,
        idle_thinking_turns: int,
        hud: bool,
        result_screen: bool,
        life_game: bool,
        key_throttle: float,
        load_in_4bit: bool,
    ) -> None:
        assert action_space.shape == (2,), action_space.shape
        # 思考なしのターンがこの数だけ続く前に思考させる
        assert force_thinking_turns >= 1, force_thinking_turns
        self.force_thinking_turns = force_thinking_turns
        # 何も操作しないターンがこの数だけ続いたら思考させる
        assert idle_thinking_turns >= 1, idle_thinking_turns
        self.idle_thinking_turns = idle_thinking_turns
        self.device = torch.device("cuda")
        # W か S を押し続けたときの前進・後退の強さ
        assert 0.0 < key_throttle <= 1.0, key_throttle
        self.key_throttle = key_throttle
        self.vlm, self.processor = load_model(model_id, self.device, load_in_4bit)
        self.vlm.eval().requires_grad_(False)
        self.result_screen = result_screen
        self.life_game = life_game
        status_tip = self.STATUS_TIP.format(lives=self.STATUS_LIVES[life_game])
        screen_tips = status_tip * hud + self.RESULT_TIP[life_game] * result_screen
        system_prompt = (
            Path(__file__)
            .with_name("lumine2_prompt.txt")
            .read_text()
            .strip()
            .format(screen_tips=screen_tips)
        )
        self.system_text = f"<|im_start|>system\n{system_prompt}{TURN_END}"
        # 描画の見出しには目標の段落だけを出す
        self.objective = system_prompt.split("**Overall objective**\n")[1].split("\n")[0]
        tokenizer = self.processor.tokenizer
        self.thought_start_id, self.thought_end_id, self.action_start_id, self.action_end_id = (
            tokenizer.convert_tokens_to_ids(
                ["<|thought_start|>", "<|thought_end|>", "<|action_start|>", "<|action_end|>"]
            )
        )
        # 成功したエピソードの終わりの思考したターンごとの (画像, 返答)。エピソードをまたいで残す
        self.results: list[tuple[np.ndarray, str]] = []
        # 直前まで続いている失敗の、結果を読んだ思考したターン
        self.failure: list[tuple[np.ndarray, str]] = []
        # 最初の観測がエピソードを始める
        self._previous_done = True
        self._reset()

    def _reset(self) -> None:
        """エピソードの文脈を空にする。"""
        # このエピソードで思考したターンごとの (画像, 返答)
        self.episodes: list[tuple[np.ndarray, str]] = []
        self.turns_since_thought = 0
        # 何も操作しないターンが続いている数。エピソードの最初のターンは思考させる
        self.idle_turns = self.idle_thinking_turns
        # 直近のターンを積んだキャッシュ。None なら次のターンで思考したターンまでを読み直す
        self.cache: DynamicCache | None = None
        self.next_position = 0
        # いまのターンの操作のうち、まだ実行していない環境のステップごとの行動
        self.pending: list[np.ndarray] = []
        self.thought = ""
        self.reply = ""

    @torch.no_grad()
    def select_action(
        self,
        global_step: int,
        obs: dict,
        reward: float,
        terminated: bool,
        truncated: bool,
        info: dict,
    ) -> StepResult:
        if self._previous_done:
            self._reset()
        self._previous_done = terminated or truncated
        frame = (obs["image"].transpose(1, 2, 0) * 255.0).astype(np.uint8)
        if self.result_screen and self._previous_done:
            success = info["success"]
            self.idle_turns = self.idle_thinking_turns
            # 成功なら、そこに至った計画と結果を読んだ思考を残す。失敗なら、結果を読んだ思考を
            # 次に成功するまで残す
            if self._turn(frame):
                kept = self.results + self.episodes[-2:] * success
                self.results = kept[-self.RESULTS_MAX :]
                failures = self.failure + self.episodes[-1:]
                self.failure = failures[-self.FAILURES_MAX[self.life_game] :] * (not success)
        if not self.pending:
            self._turn(frame)
        action = self.pending.pop(0)
        panel = overlay_caption(
            np.zeros((2, self.PANEL_WIDTH_PX, 3), dtype=np.uint8),
            f"{self.thought} {self.reply.replace('<|', ' <|')}",
        )
        return StepResult(
            action=action,
            metrics={},
            panels={"lumine2": panel},
            texts={"prompt": self.objective, "thought": self.thought, "reply": self.reply},
        )

    def on_episode_end(self, score: float) -> None:
        pass

    def _turn(self, frame: np.ndarray) -> bool:
        """画面 (H, W, 3) を読ませて返答を生成し、その操作を ``pending`` に積む。思考が
        出たかを返す。"""
        prefix, images = TURN_END, [frame]
        if self.cache is None:
            self.cache = DynamicCache(config=self.vlm.config.text_config)
            self.next_position = 0
            history = (self.results + self.failure + self.episodes)[-self.EPISODES_MAX :]
            prefix = self.system_text + "".join(
                f"{USER_TURN}{ASSISTANT_HEAD}{reply}{TURN_END}" for _, reply in history
            )
            images = [image for image, _ in history] + [frame]
        logits = self._read(prefix + USER_TURN + ASSISTANT_HEAD, images)

        # 最初のトークンは思考を始めるか操作を始めるかのどちらか
        starts = torch.tensor([self.thought_start_id, self.action_start_id], device=self.device)
        start_logits = logits[starts]
        if (
            self.turns_since_thought >= self.force_thinking_turns - 1
            or self.idle_turns >= self.idle_thinking_turns
        ):
            start_logits[1] = -torch.inf
        token = int(starts[self._sample(start_logits, self.ACTION_TOP_P)])
        thinking = token == self.thought_start_id
        tokens = [token]
        while token != self.action_end_id and len(tokens) < self.MAX_NEW_TOKENS:
            logits = self._read_token(token)
            token = self._sample(logits, self.THOUGHT_TOP_P if thinking else self.ACTION_TOP_P)
            thinking = thinking and token != self.thought_end_id
            tokens.append(token)
        self._read_token(token)

        self.reply = self.processor.tokenizer.decode(tokens)
        match = REPLY_PATTERN.fullmatch(self.reply)
        # 書式から外れた返答は公式のクライアントと同じく何も操作しない
        self.pending = [np.zeros(2, dtype=np.float32)] * self.ENV_STEPS_PER_TURN
        if match is not None:
            self.pending = self._to_actions(int(match["dx"]), match["keys"])
        self.turns_since_thought += 1
        self.idle_turns = (self.idle_turns + 1) * int(not np.any(self.pending))
        # 思考したターンは残し、直近のターンは捨てる。書式から外れた返答も文脈に残さない
        if match is None or match["thought"] is not None:
            self.cache = None
        thought = match is not None and match["thought"] is not None
        if thought:
            self.thought = match["thought"].strip()
            self.episodes = (self.episodes + [(frame, self.reply)])[-self.EPISODES_MAX :]
            self.turns_since_thought = 0
            self.idle_turns = 0
        return thought

    def _to_actions(self, dx: int, keys: str) -> list[np.ndarray]:
        """マウスの横の移動とキーの区切りの並びを、環境のステップごとの行動 (前進, 右旋回) にする。
        W と S は前進と後退、D と A とマウスの横の移動は右と左の旋回。"""
        chunks = [chunk.split() for chunk in keys.split("<|action_sep|>")[1:]]
        chunks += [[]] * (self.KEY_CHUNKS - len(chunks))
        forward = [
            (float("W" in chunk) - float("S" in chunk)) * self.key_throttle for chunk in chunks
        ]
        turn = [
            float("D" in chunk) - float("A" in chunk) + dx / self.MOUSE_FULL_TURN
            for chunk in chunks
        ]
        per_chunk = np.array([forward, turn], dtype=np.float32).T
        per_step = per_chunk.reshape(self.ENV_STEPS_PER_TURN, -1, 2).mean(axis=1)
        return list(np.clip(per_step, -1.0, 1.0))

    def _sample(self, logits: torch.Tensor, top_p: float) -> int:
        """ロジット (N,) から、確率の大きい順に足して top_p に届くまでの中で1つ選ぶ。"""
        probs, order = logits.float().softmax(dim=-1).sort(descending=True)
        probs[probs.cumsum(dim=-1) - probs >= top_p] = 0.0
        return int(order[torch.multinomial(probs, 1)])

    def _read(self, text: str, images: list[np.ndarray]) -> torch.Tensor:
        """文と画像をキャッシュの続きに読ませ、次のトークンのロジット (vocab,) を返す。"""
        inputs = self.processor(text=[text], images=images, return_tensors="pt").to(self.device)
        # キャッシュに続けて読むときは M-RoPE の位置を VLM が作れないので、この分だけで作ってずらす
        positions, _ = self.vlm.model.get_rope_index(
            inputs["input_ids"],
            mm_token_type_ids=inputs["mm_token_type_ids"],
            image_grid_thw=inputs["image_grid_thw"],
        )
        positions = positions + self.next_position
        self.next_position = int(positions.max()) + 1
        outputs = self.vlm(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"],
            mm_token_type_ids=inputs["mm_token_type_ids"],
            position_ids=positions,
            cache=self.cache,
            use_cache=True,
            logits_to_keep=1,
        )
        return outputs.logits[0, -1]

    def _read_token(self, token: int) -> torch.Tensor:
        """生成したトークン1つをキャッシュの続きに読ませ、次のトークンのロジット (vocab,) を返す。"""
        outputs = self.vlm(
            input_ids=torch.tensor([[token]], device=self.device),
            position_ids=torch.full((3, 1, 1), self.next_position, device=self.device),
            cache=self.cache,
            use_cache=True,
        )
        self.next_position += 1
        return outputs.logits[0, -1]
