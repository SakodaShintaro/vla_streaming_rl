# SPDX-License-Identifier: MIT
"""Lumine 2 を学習なしで Animal-AI のアリーナに走らせる。

``lumine2.life_game`` が false なら、``eval_levels`` と ``eval_variants`` のアリーナを1回ずつ
走らせる。結果は scripts/test_trained_agent.py と同じ形（test_result.tsv、summary.txt、
``episode_log/<arena>``）で、Hydra の出力先に残す。

    uv run python scripts/test_lumine2.py agent=lumine2 env=animalai exp_name=level01 \
        'env_factory.eval_levels=["01"]'

true なら、``train_levels`` のアリーナをステージとするライフ制のゲーム（環境の life モード）を
``lumine2.games`` 回終わるまで遊ばせる。失敗したらライフを1つ使って同じステージをやり直し、
ライフが尽きたら最初のステージに戻る。エピソードごとの結果を game_result.tsv に、ゲームごとに
成功したステージの数を summary.txt に残す。

    uv run python scripts/test_lumine2.py agent=lumine2 env=animalai exp_name=life01 \
        lumine2.life_game=true 'env_factory.train_levels=["01"]'
"""

import os

# キャッシュの続きに画面を読ませるときはマスクがあり、transformers の SDPA は既定でキャッシュの
# K と V を GQA のヘッド数ぶん複製する（force_thinking_turns の上限まで積むと1層で 2GB 近い）。
# 複製せずに enable_gqa で計算させる（PyTorch 2.15 ではマスクがあっても省メモリのカーネルで動き、
# 結果は変わらない）。積むほど大きな確保が続くので、断片化で落ちないように expandable_segments も使う
os.environ["TRANSFORMERS_SDPA_FORCE_GQA"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from vla_streaming_rl.script_setup import setup_runtime

setup_runtime()

from collections import Counter
from pathlib import Path

# torchvision が読み込む av より先に読み込む。後になると、render の cv2.waitKey が返らなくなる
import cv2  # noqa: F401
import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from vla_streaming_rl.agents.lumine2_agent import Lumine2Agent
from vla_streaming_rl.episode_log import save_episode_data
from vla_streaming_rl.script_setup import disable_render_if_headless, resolve_seed, seed_everything
from vla_streaming_rl.testbed import run_arena, run_testbed
from vla_streaming_rl.wrappers import GameScreenWrapper, make_env


def run_games(
    agent: Lumine2Agent,
    env,
    seed: int,
    render: bool,
    render_scale: float,
    window_name: str,
    result_dir: Path,
    games: int,
) -> None:
    """ライフ制のゲームを ``games`` 回終わるまで遊ばせる。"""
    selector = env.unwrapped.selector
    prev_action = np.zeros(env.action_space.shape, dtype=np.float32)
    cleared: Counter[int] = Counter()
    episode = 0
    with open(result_dir / "game_result.tsv", "w") as f:
        f.write("game\tstage\tlives_left\tarena\tsuccess\tscore\n")
        while selector.info(0)["games_ended"] < games:
            # このエピソードを始める時点の、何ゲーム目か・ステージ・残りのライフ
            start = selector.info(0)
            game = start["games_ended"] + 1
            arena_name, success, score, record, prev_action = run_arena(
                agent, env, seed, render, render_scale, window_name, 0, prev_action
            )
            episode += 1
            save_episode_data(result_dir / "episode_log", f"{episode:03d}_{arena_name}", record)
            cleared[game] += int(success)
            row = (
                f"{game}\t{start['stage']}\t{start['lives_left']}\t{arena_name}"
                f"\t{int(success)}\t{score:.6f}"
            )
            f.write(row + "\n")
            f.flush()
            print(row)
    summary = [f"game {game}: cleared {cleared[game]} stages" for game in range(1, games + 1)]
    (result_dir / "summary.txt").write_text("\n".join(summary) + "\n")


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(args: DictConfig) -> None:
    result_dir = Path(HydraConfig.get().runtime.output_dir)
    os.chdir(hydra.utils.get_original_cwd())
    assert args.agent_type == "lumine2" and args.env_id == "AnimalAI-v0", (
        args.agent_type,
        args.env_id,
    )
    seed = resolve_seed(args.seed)
    seed_everything(seed)

    life_game = args.lumine2.life_game
    env_factory = OmegaConf.merge(
        args.env_factory,
        {"mode": ("eval", "life")[life_game], "resolution": args.lumine2.resolution},
    )
    env = make_env(args.env_id, env_factory, result_dir=None, seed=seed)
    env = GameScreenWrapper(
        env,
        screen=args.lumine2.screen,
        hud=args.lumine2.hud,
        result_screen=args.lumine2.result_screen,
        life_game=life_game,
    )
    agent = Lumine2Agent(
        action_space=env.action_space,
        model_id=args.lumine2.model_id,
        force_thinking_turns=args.lumine2.force_thinking_turns,
        idle_thinking_turns=args.lumine2.idle_thinking_turns,
        hud=args.lumine2.hud,
        result_screen=args.lumine2.result_screen,
        life_game=life_game,
        key_throttle=args.lumine2.key_throttle,
        load_in_4bit=args.lumine2.load_in_4bit,
    )
    render = disable_render_if_headless(args.render)
    if life_game:
        run_games(
            agent, env, seed, render, args.render_scale, args.env_id, result_dir, args.lumine2.games
        )
    else:
        # 学習していないので、どのアリーナも学習で見ていない側に数える
        run_testbed(agent, env, seed, render, args.render_scale, args.env_id, 0, result_dir, set())
    env.close()


if __name__ == "__main__":
    main()
