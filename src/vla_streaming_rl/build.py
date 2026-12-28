# SPDX-License-Identifier: MIT
import numpy as np
from gymnasium import Env
from omegaconf import DictConfig

from vla_streaming_rl.agents.instruction import ENV_INSTRUCTIONS, TOPDOWN_INSTRUCTION
from vla_streaming_rl.image_obs import image_obs_names
from vla_streaming_rl.jax_vla.checkpoint import Agent, Network
from vla_streaming_rl.jax_vla.off_policy_agent import OffPolicyAgent
from vla_streaming_rl.jax_vla.off_policy_network import OffPolicyNetwork
from vla_streaming_rl.jax_vla.segment_ac_agent import SegmentACAgent
from vla_streaming_rl.jax_vla.segment_ac_network import SegmentACNetwork
from vla_streaming_rl.jax_vla.streaming_ac_network import StreamingACNetwork
from vla_streaming_rl.jax_vla.streaming_agent import StreamingAgent
from vla_streaming_rl.jax_vla.streaming_pathwise_network import StreamingPathwiseNetwork
from vla_streaming_rl.reward_scaler import build_reward_scaler


def _instruction(env: Env, args: DictConfig) -> str:
    instruction = ENV_INSTRUCTIONS[args.env_id]
    if "topdown_image" in image_obs_names(env.observation_space):
        instruction = f"{instruction} {TOPDOWN_INSTRUCTION}"
    return instruction


def _streaming_agent(
    env: Env,
    args: DictConfig,
    image_names: tuple[str, ...],
    network: StreamingACNetwork | StreamingPathwiseNetwork,
) -> StreamingAgent:
    return StreamingAgent(
        action_space=env.action_space,
        image_names=image_names,
        network=network,
        gamma=args.gamma,
        use_done=args.use_done,
        reset_on_episode_end=args.reset_on_episode_end,
        instruction=_instruction(env, args),
        # 相対姿勢の補助損失の教師は、使うときだけ info から作る
        pose_position_scale=float(args.pose_aux_position_scale) if args.pose_aux else None,
    )


def build_all(env: Env, args: DictConfig) -> tuple[Network, Agent]:
    """config が表すネットワークとエージェント（凍結した VLM が観測を読む VLA）を、どの入口のスクリプトでも
    同じようにつないだもの。"""
    image_names = image_obs_names(env.observation_space)
    network_args = {
        "image_shapes": [env.observation_space[name].shape for name in image_names],
        "action_dim": env.action_space.shape[0],
        "args": args,
        # 乱数の鍵は seed_everything で決めた numpy の乱数から作る
        "seed": int(np.random.randint(0, 2**31 - 1)),
    }
    if args.agent_type == "off_policy":
        network = OffPolicyNetwork(**network_args)
        agent = OffPolicyAgent(
            action_space=env.action_space,
            image_names=image_names,
            network=network,
            normalizing_by_return=args.normalizing_by_return,
            reward_scaler=build_reward_scaler(args.reward_scale_mode, args.fixed_reward_scale),
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
            max_grad_norm=args.max_grad_norm,
            use_done=args.use_done,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            lora_lr=args.lora_lr,
            lora_beta1=args.lora_beta1,
            weight_decay=args.weight_decay,
            buffer_size=args.replay_buffer.size,
            priority_alpha=args.replay_buffer.priority_alpha,
            priority_beta=args.replay_buffer.priority_beta,
            priority_epsilon=args.replay_buffer.priority_epsilon,
            reset_on_episode_end=args.reset_on_episode_end,
            streaming_update=args.streaming_update,
            instruction=_instruction(env, args),
        )
    elif args.agent_type == "streaming_ac":
        network = StreamingACNetwork(**network_args)
        agent = _streaming_agent(env, args, image_names, network)
    elif args.agent_type == "streaming_pathwise":
        network = StreamingPathwiseNetwork(**network_args)
        agent = _streaming_agent(env, args, image_names, network)
    elif args.agent_type == "segment_ac":
        # 学習の区間は、流れがエピソードの境目で切れないことを前提にする
        assert not args.reset_on_episode_end
        network = SegmentACNetwork(**network_args)
        agent = SegmentACAgent(
            action_space=env.action_space,
            image_names=image_names,
            network=network,
            gamma=args.gamma,
            use_done=args.use_done,
            segment_ticks=args.segment_ticks,
            instruction=_instruction(env, args),
        )
    else:
        assert False, args.agent_type
    return network, agent
