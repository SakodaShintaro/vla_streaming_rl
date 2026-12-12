# SPDX-License-Identifier: MIT
import hydra
from gymnasium import Env
from omegaconf import DictConfig

from vla_streaming_rl.agents.cnn_agent import CNNAgent
from vla_streaming_rl.agents.instruction import ENV_INSTRUCTIONS, TOPDOWN_INSTRUCTION
from vla_streaming_rl.agents.siglip_agent import SiglipAgent
from vla_streaming_rl.agents.vla_agent import VLAAgent
from vla_streaming_rl.image_obs import image_obs_names
from vla_streaming_rl.networks.cnn_actor_critic_with_action_value import (
    CNNActorCriticWithActionValue,
)
from vla_streaming_rl.networks.siglip_actor_critic_with_action_value import (
    SiglipActorCriticWithActionValue,
)
from vla_streaming_rl.networks.vla_actor_critic_with_action_value import (
    VLAActorCriticWithActionValue,
)
from vla_streaming_rl.reward_scaler import build_reward_scaler


def build_all(
    env: Env, args: DictConfig
) -> (
    tuple[VLAActorCriticWithActionValue, VLAAgent]
    | tuple[SiglipActorCriticWithActionValue, SiglipAgent]
    | tuple[CNNActorCriticWithActionValue, CNNAgent]
):
    """config の agent が表すネットワークとエージェントを、どの入口のスクリプトでも同じように
    つないだもの。"""
    if args.agent_type == "vla":
        return build_vla(env, args)
    elif args.agent_type == "vla_jax":
        return build_vla_jax(env, args)
    elif args.agent_type == "siglip":
        return build_siglip(env, args)
    elif args.agent_type == "cnn":
        return build_cnn(env, args)
    else:
        raise AssertionError(f"Unknown agent_type: {args.agent_type}")


def _instruction(env: Env, args: DictConfig) -> str:
    instruction = ENV_INSTRUCTIONS[args.env_id]
    if "topdown_image" in image_obs_names(env.observation_space):
        instruction = f"{instruction} {TOPDOWN_INSTRUCTION}"
    return instruction


def build_vla(env: Env, args: DictConfig) -> tuple[VLAActorCriticWithActionValue, VLAAgent]:
    image_names = image_obs_names(env.observation_space)
    # ヘッドのクラスと設定は config の policy_head / value_head / prediction_head が決め、
    # ネットワークは自分しか知らない状態の幅と action_dim を呼び出し時に渡す。
    # 4 ビットに量子化した VLM を含みうるので .to(device) はせず、内部で cuda に置く
    network = VLAActorCriticWithActionValue(
        image_shapes=[env.observation_space[name].shape for name in image_names],
        action_space_shape=env.action_space.shape,
        value_head_factory=hydra.utils.instantiate(args.value_head),
        policy_head_factory=hydra.utils.instantiate(args.policy_head),
        prediction_head_factory=hydra.utils.instantiate(args.prediction_head),
        critic_loss_weight=args.critic_loss_weight,
        infer_best_of_n=args.infer_best_of_n,
        vla_config=args.vla,
        # LoRA 付きの GDN の層は streaming の更新の RTRL で学ぶので、そのときだけ持つ
        use_lora_gdn=args.streaming_update,
    )
    agent = VLAAgent(
        action_space=env.action_space,
        image_names=image_names,
        network=network,
        normalizing_by_return=args.normalizing_by_return,
        reward_scaler=build_reward_scaler(args.reward_scale_mode, args.fixed_reward_scale),
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        max_grad_norm=args.max_grad_norm,
        use_done=args.use_done,
        seq_len=network.seq_len,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        lora_lr=args.lora_lr,
        lora_beta1=args.lora_beta1,
        weight_decay=args.weight_decay,
        buffer_size=args.replay_buffer.size,
        buffer_device=args.replay_buffer.device,
        priority_alpha=args.replay_buffer.priority_alpha,
        priority_beta=args.replay_buffer.priority_beta,
        priority_epsilon=args.replay_buffer.priority_epsilon,
        reset_on_episode_end=args.reset_on_episode_end,
        streaming_update=args.streaming_update,
        instruction=_instruction(env, args),
    )
    return network, agent


def build_vla_jax(env: Env, args: DictConfig):
    """VLA の JAX 版。ネットワークの構成は build_vla と同じ config から作る。"""
    import numpy as np

    from vla_streaming_rl.jax_vla.agent import JaxVLAAgent
    from vla_streaming_rl.jax_vla.network import JaxVLANetwork

    image_names = image_obs_names(env.observation_space)
    network = JaxVLANetwork(
        image_shapes=[env.observation_space[name].shape for name in image_names],
        action_dim=env.action_space.shape[0],
        args=args,
        use_lora_gdn=args.streaming_update,
        # 乱数の鍵は seed_everything で決めた numpy の乱数から作る
        seed=int(np.random.randint(0, 2**31 - 1)),
    )
    agent = JaxVLAAgent(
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
        buffer_device=args.replay_buffer.device,
        priority_alpha=args.replay_buffer.priority_alpha,
        priority_beta=args.replay_buffer.priority_beta,
        priority_epsilon=args.replay_buffer.priority_epsilon,
        reset_on_episode_end=args.reset_on_episode_end,
        streaming_update=args.streaming_update,
        instruction=_instruction(env, args),
    )
    return network, agent


def build_siglip(
    env: Env, args: DictConfig
) -> tuple[SiglipActorCriticWithActionValue, SiglipAgent]:
    image_names = image_obs_names(env.observation_space)
    instruction = _instruction(env, args)
    network = SiglipActorCriticWithActionValue(
        image_shapes=[env.observation_space[name].shape for name in image_names],
        action_space_shape=env.action_space.shape,
        value_head_factory=hydra.utils.instantiate(args.value_head),
        policy_head_factory=hydra.utils.instantiate(args.policy_head),
        prediction_head_factory=hydra.utils.instantiate(args.prediction_head),
        critic_loss_weight=args.critic_loss_weight,
        siglip_config=args.siglip,
        reset_on_episode_end=args.reset_on_episode_end,
    )
    agent = SiglipAgent(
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
        weight_decay=args.weight_decay,
        buffer_size=args.replay_buffer.size,
        buffer_device=args.replay_buffer.device,
        priority_alpha=args.replay_buffer.priority_alpha,
        priority_beta=args.replay_buffer.priority_beta,
        priority_epsilon=args.replay_buffer.priority_epsilon,
        instruction=instruction,
        reset_on_episode_end=args.reset_on_episode_end,
        streaming_update=args.streaming_update,
        lora_lr=args.lora_lr,
        lora_beta1=args.lora_beta1,
    )
    return network, agent


def build_cnn(env: Env, args: DictConfig) -> tuple[CNNActorCriticWithActionValue, CNNAgent]:
    image_names = image_obs_names(env.observation_space)
    network = CNNActorCriticWithActionValue(
        image_shapes=[env.observation_space[name].shape for name in image_names],
        action_space_shape=env.action_space.shape,
        value_head_factory=hydra.utils.instantiate(args.value_head),
        policy_head_factory=hydra.utils.instantiate(args.policy_head),
        prediction_head_factory=hydra.utils.instantiate(args.prediction_head),
        critic_loss_weight=args.critic_loss_weight,
        cnn_config=args.cnn,
    )
    agent = CNNAgent(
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
        weight_decay=args.weight_decay,
        buffer_size=args.replay_buffer.size,
        buffer_device=args.replay_buffer.device,
        priority_alpha=args.replay_buffer.priority_alpha,
        priority_beta=args.replay_buffer.priority_beta,
        priority_epsilon=args.replay_buffer.priority_epsilon,
        instruction=_instruction(env, args),
    )
    return network, agent
