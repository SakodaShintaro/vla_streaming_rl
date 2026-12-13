# SPDX-License-Identifier: MIT
"""JAX 版の VLA（src/vla_streaming_rl/jax_vla）が PyTorch 版と同じ計算をしているかを確かめる。

- encoder: CarRacing の観測を流し、凍結した Qwen3.5 が返す画像のトークンの表現を、PyTorch の参照実装
  （scripts/jax_vla_reference.py）と比べる
- heads: ヘッドの重みを PyTorch から写し、状態の作り方と、同じ乱数でのヘッドの損失・勾配・状態を比べる
- lora: LoRA 付きの GDN の層の出力と RTRL の感度を LoRAGDNLayer と比べる

    uv run python scripts/check_jax_vla.py --part encoder --steps 24 --window 4 --overrides
    uv run python scripts/check_jax_vla.py --part encoder --steps 24 --window 4 \
        --overrides vla.fresh_window_steps=3
    uv run python scripts/check_jax_vla.py --part heads --steps 0 --window 0 \
        --overrides policy_head=tanh value_head=hyperspherical value_head.num_bins=51
"""

import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["encoder", "heads", "lora"], required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--window", type=int, required=True, help="encoder: stream_window_steps")
    parser.add_argument(
        "--overrides", nargs="*", required=True, help="hydra の上書き（例: policy_head=tanh）"
    )
    return parser.parse_args()


from vla_streaming_rl.script_setup import setup_runtime

setup_runtime()

import functools
import sys

import jax
import jax.numpy as jnp
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from vla_streaming_rl.image_obs import image_obs_names
from vla_streaming_rl.scalar_obs import SCALAR_OBS_DIM, read_scalar_obs
from vla_streaming_rl.wrappers import make_env


def compose_config(overrides: list[str]):
    with initialize_config_dir(config_dir=f"{sys.path[0]}/../configs", version_base=None):
        return compose(config_name="default", overrides=["exp_name=check", *overrides])


def report(name: str, ref: np.ndarray, out: np.ndarray) -> float:
    ref, out = np.asarray(ref, np.float64).ravel(), np.asarray(out, np.float64).ravel()
    rel = np.linalg.norm(out - ref) / max(np.linalg.norm(ref), 1e-12)
    cos = out @ ref / max(np.linalg.norm(out) * np.linalg.norm(ref), 1e-12)
    print(f"{name:40s} rel err {rel:.3e}  cos {cos:.6f}")
    return rel


def check_encoder(steps: int, window: int, overrides: list[str]) -> None:
    from jax_vla_reference.encoder import ReferenceEncoder

    from vla_streaming_rl.jax_vla.encoder import StreamEncoder

    cfg = compose_config(
        ["agent=vla", "env=car_racing", f"vla.stream_window_steps={window}", *overrides]
    )
    env = make_env(cfg.env_id, cfg.env_factory, result_dir=None, seed=0)
    names = image_obs_names(env.observation_space)
    shapes = [env.observation_space[name].shape for name in names]
    torch_encoder = ReferenceEncoder(
        image_shapes=shapes,
        action_dim=env.action_space.shape[0],
        vla_config=cfg.vla,
        use_lora_gdn=False,
        device="cuda",
    )
    # bf16 どうしの差は丸めで大きくなるので、fp32 の PyTorch 版を参照にして、PyTorch（bf16）と
    # JAX（bf16）の参照からの外れ方を比べる
    # 4 ビットのモデルは fp32 にできないので、量子化なしで読んだ fp32 のモデルの線形写像の重みを、4 ビットの
    # モデルが順伝播で使う値（量子化して戻した値）に置き換えたものを参照にする
    torch_encoder32 = ReferenceEncoder(
        image_shapes=shapes,
        action_dim=env.action_space.shape[0],
        vla_config=OmegaConf.merge(cfg.vla, {"load_in_4bit": False}),
        use_lora_gdn=False,
        device="cuda",
    )
    torch_encoder32.vlm.float()
    if cfg.vla.load_in_4bit:
        import bitsandbytes

        modules32 = dict(torch_encoder32.vlm.named_modules())
        replaced = 0
        for name, module in torch_encoder.vlm.named_modules():
            if isinstance(module, bitsandbytes.nn.Linear4bit):
                weight = bitsandbytes.functional.dequantize_4bit(
                    module.weight.data, module.weight.quant_state
                ).float()
                change = (weight - modules32[name].weight).norm() / modules32[name].weight.norm()
                assert change > 1e-3, (name, change.item())
                modules32[name].weight.data.copy_(weight)
                replaced += 1
        print(f"replaced {replaced} linear weights with their 4-bit values")
    jax_encoder = StreamEncoder(
        model_id=cfg.vla.model_id,
        image_shapes=shapes,
        image_layer_start=cfg.vla.image_layer_start,
        image_layer_stop=cfg.vla.image_layer_stop,
        lora_start=None,
        stream_window_steps=cfg.vla.stream_window_steps,
        fresh_window_steps=cfg.vla.fresh_window_steps,
        max_step_tokens=cfg.vla.max_step_tokens,
        max_prompt_tokens=cfg.vla.max_prompt_tokens,
        load_in_4bit=cfg.vla.load_in_4bit,
    )
    instruction = "Drive the red car along the gray road."
    # 前処理とトークン列が同じか
    obs, info = env.reset(seed=0)
    images = [obs[name] for name in names]
    scalar_obs = read_scalar_obs(obs)
    action = np.zeros(3, dtype=np.float32)
    inputs, _ = torch_encoder.step_inputs(
        [torch.from_numpy(i).cuda() for i in images], scalar_obs, action, 0.0, 0
    )
    ids, _ = jax_encoder._step_ids(jax_encoder._step_text(scalar_obs, action, 0.0))
    assert (inputs["input_ids"][0].cpu().numpy() == ids).all()
    from vla_streaming_rl.jax_vla import qwen

    patches = qwen.patchify(
        jnp.asarray(np.stack(images)),
        jax_encoder.resize_h,
        jax_encoder.resize_w,
        jax_encoder.vision_config,
    )
    report("pixel patches", inputs["pixel_values"].cpu().numpy(), np.asarray(patches))
    with torch.no_grad():
        ref_vision = torch_encoder32.vlm.model.visual(
            inputs["pixel_values"].float(), grid_thw=inputs["image_grid_thw"]
        ).pooler_output
        bf16_vision = torch_encoder.vlm.model.visual(
            inputs["pixel_values"], grid_thw=inputs["image_grid_thw"]
        ).pooler_output
    out_vision = jax_encoder.vision(np.stack(images))
    ref_vision = ref_vision.cpu().numpy()
    report("vision tower torch bf16 vs fp32", ref_vision, bf16_vision.float().cpu().numpy())
    report("vision tower jax bf16 vs fp32", ref_vision, np.asarray(out_vision, np.float32))

    worst_torch, worst_jax = 0.0, 0.0
    rng = np.random.default_rng(0)
    for step in range(steps):
        reset = step == 0 or step == steps // 2
        reward = float(rng.normal())
        torch_images = [torch.from_numpy(i).cuda() for i in images]
        with torch.no_grad():
            ref = (
                torch_encoder32.represent(
                    torch_images, scalar_obs, action, reward, instruction, reset
                )
                .cpu()
                .numpy()
            )
            bf16 = (
                torch_encoder.represent(
                    torch_images, scalar_obs, action, reward, instruction, reset
                )
                .cpu()
                .numpy()
            )
        out, _, _ = jax_encoder.represent(images, scalar_obs, action, reward, instruction, reset)
        worst_torch = max(worst_torch, report(f"step {step} torch bf16 vs fp32", ref, bf16))
        worst_jax = max(worst_jax, report(f"step {step} jax bf16 vs fp32", ref, np.asarray(out)))
        action = rng.uniform(-1, 1, 3).astype(np.float32)
        obs, reward, term, trunc, info = env.step(action)
        images = [obs[name] for name in names]
        scalar_obs = read_scalar_obs(obs)
    print(f"worst representation rel err: torch bf16 {worst_torch:.3e}, jax bf16 {worst_jax:.3e}")


def to_jax(t: torch.Tensor) -> jax.Array:
    return jnp.asarray(t.detach().float().cpu().numpy())


def linear_params(m) -> dict:
    out = {"w": to_jax(m.weight)}
    if m.bias is not None:
        out["b"] = to_jax(m.bias)
    return out


def spatial_params(b) -> dict:
    return {
        "ln1": linear_params(b.ln1),
        "ln2": linear_params(b.ln2),
        "query": linear_params(b.attn.query),
        "key": linear_params(b.attn.key),
        "value": linear_params(b.attn.value),
        "proj": linear_params(b.attn.proj),
        "q_norm": linear_params(b.attn.q_norm),
        "k_norm": linear_params(b.attn.k_norm),
        "fc1": linear_params(b.mlp[0]),
        "fc2": linear_params(b.mlp[2]),
        "attn_gamma": to_jax(b.attn_gamma),
        "mlp_gamma": to_jax(b.mlp_gamma),
    }


def simba_params(b) -> dict:
    return {"fc1": linear_params(b.net[1]), "fc2": linear_params(b.net[3])}


def timm_params(b) -> dict:
    assert b.attn.qkv.bias is None
    return {
        "norm1": linear_params(b.norm1),
        "qkv": linear_params(b.attn.qkv),
        "proj": linear_params(b.attn.proj),
        "norm2": linear_params(b.norm2),
        "fc1": linear_params(b.mlp.fc1),
        "fc2": linear_params(b.mlp.fc2),
    }


class First:
    """先頭の次元（大きさ 1）を落として読むパラメータ。勾配は元のパラメータに付くので、落とす前を持つ。"""

    def __init__(self, tensor: torch.Tensor) -> None:
        assert tensor.shape[0] == 1, tensor.shape
        self.tensor = tensor


def torch_tree(module_tree, read) -> dict:
    """PyTorch のパラメータを JAX の木の形に並べたものの葉を ``read`` で読む（値や勾配）。"""
    return jax.tree.map(read, module_tree)


def linear_tensors(m) -> dict:
    out = {"w": m.weight}
    if m.bias is not None:
        out["b"] = m.bias
    return out


def simba_tensors(b) -> dict:
    return {"fc1": linear_tensors(b.net[1]), "fc2": linear_tensors(b.net[3])}


def spatial_tensors(b) -> dict:
    return {
        "ln1": linear_tensors(b.ln1),
        "ln2": linear_tensors(b.ln2),
        "query": linear_tensors(b.attn.query),
        "key": linear_tensors(b.attn.key),
        "value": linear_tensors(b.attn.value),
        "proj": linear_tensors(b.attn.proj),
        "q_norm": linear_tensors(b.attn.q_norm),
        "k_norm": linear_tensors(b.attn.k_norm),
        "fc1": linear_tensors(b.mlp[0]),
        "fc2": linear_tensors(b.mlp[2]),
        "attn_gamma": b.attn_gamma,
        "mlp_gamma": b.mlp_gamma,
    }


def timm_tensors(b) -> dict:
    assert b.attn.qkv.bias is None
    return {
        "norm1": linear_tensors(b.norm1),
        "qkv": linear_tensors(b.attn.qkv),
        "proj": linear_tensors(b.attn.proj),
        "norm2": linear_tensors(b.norm2),
        "fc1": linear_tensors(b.mlp.fc1),
        "fc2": linear_tensors(b.mlp.fc2),
    }


def mlp_tensors(m) -> dict:
    return {
        "fc_in": linear_tensors(m.fc_in),
        "fc_mid": [simba_tensors(b) for b in m.fc_mid],
        "fc_out": linear_tensors(m.fc_out),
    }


def policy_tensors(policy, kind: str) -> tuple[dict, dict]:
    """方策ヘッドのパラメータと状態を、JAX の木の形に並べた PyTorch のテンソル。"""
    if kind == "meanflow":
        params = {
            **mlp_tensors(policy),
            "t1": linear_tensors(policy.t_embedder.mlp[0]),
            "t2": linear_tensors(policy.t_embedder.mlp[2]),
            "i1": linear_tensors(policy.interval_embedder.mlp[0]),
            "i2": linear_tensors(policy.interval_embedder.mlp[2]),
        }
        return params, {}
    elif kind == "tanh":
        params = {
            "fc_in": linear_tensors(policy.fc_in),
            "fc_mid": [simba_tensors(b) for b in policy.fc_mid],
            "fc_mean": linear_tensors(policy.fc_mean),
            "fc_log_std": linear_tensors(policy.fc_log_std),
        }
        return params, {"log_temperature": policy.log_temperature}
    else:
        raise AssertionError(kind)


def value_tensors(value, kind: str) -> tuple[dict, dict]:
    stats = {"ranges": value.value_ranges}
    if kind == "token":
        params = {
            **mlp_tensors(value),
            "token_position": First(value.token_position),
            "token_mixer": [spatial_tensors(b) for b in value.token_mixer],
        }
    elif kind == "mlp":
        params = mlp_tensors(value)
    elif kind == "hyperspherical":
        params = {
            "embed_w": value.embed.linear.weight,
            "embed_scaler": value.embed.scaler.scaler,
            "blocks": [
                {
                    "w1": b.mlp.w1.weight,
                    "scaler": b.mlp.scaler.scaler,
                    "w2": b.mlp.w2.weight,
                    "alpha": b.alpha.scaler,
                }
                for b in value.blocks
            ],
            "value_w1": value.value_w1.weight,
            "value_scaler": value.value_scaler.scaler,
            "value_w2": value.value_w2.weight,
            "value_bias": value.value_bias,
        }
        rsnorm = value.embed.rsnorm
        stats["rsnorm"] = {"count": rsnorm.count, "mean": rsnorm.mean, "var": rsnorm.var}
    else:
        raise AssertionError(kind)
    return params, stats


def prediction_tensors(prediction, kind: str) -> tuple[dict, dict]:
    if kind == "meanflow":
        params = {
            "state_in": linear_tensors(prediction.state_in),
            "target_in": linear_tensors(prediction.target_in),
            "state_position": First(prediction.state_position),
            "target_position": First(prediction.target_position),
            "cond1": linear_tensors(prediction.condition[0]),
            "cond2": linear_tensors(prediction.condition[2]),
            "blocks": [timm_tensors(b) for b in prediction.blocks],
            "norm": linear_tensors(prediction.norm),
            "out_u": linear_tensors(prediction.out_u),
            "out_v": linear_tensors(prediction.out_v),
        }
        stats = {
            "target_mean": prediction.target_mean,
            "target_var": prediction.target_var,
            "error_mean": prediction.error_mean,
            "error_var": prediction.error_var,
        }
    elif kind == "latent_td":
        params = {
            "predictor": mlp_tensors(prediction.predictor),
            "inverse_dynamics": mlp_tensors(prediction.inverse_dynamics),
        }
        stats = {
            "target_predictor": mlp_tensors(prediction.target_predictor),
            "error_mean": prediction.error_mean,
            "error_var": prediction.error_var,
        }
    else:
        raise AssertionError(kind)
    return params, stats


class FixedRandom:
    """PyTorch のヘッドが引く乱数を、JAX が同じ鍵で引いた値に差し替える。torch.randn / randn_like /
    rand / rand_like のそれぞれに、呼ばれる順に返す値を積んでおく。"""

    def __init__(self, randn: list, randn_like: list, rand: list, rand_like: list) -> None:
        self.queues = {
            "randn": randn,
            "randn_like": randn_like,
            "rand": rand,
            "rand_like": rand_like,
        }
        self.originals = {name: torch.__dict__[name] for name in self.queues}

    def _take(self, name: str, shape: tuple[int, ...]) -> torch.Tensor:
        value = self.queues[name].pop(0)
        assert tuple(value.shape) == tuple(shape), (name, value.shape, shape)
        return torch.from_numpy(np.asarray(value)).cuda()

    def __enter__(self) -> None:
        def shape_of(args) -> tuple[int, ...]:
            return tuple(args[0]) if isinstance(args[0], tuple) else tuple(args)

        torch.randn = lambda *args, device: self._take("randn", shape_of(args))
        torch.rand = lambda *args, device: self._take("rand", shape_of(args))
        torch.randn_like = lambda x: self._take("randn_like", x.shape)
        torch.rand_like = lambda x: self._take("rand_like", x.shape)

    def __exit__(self, *exc) -> None:
        for name, original in self.originals.items():
            setattr(torch, name, original)
        leftovers = {name: len(queue) for name, queue in self.queues.items()}
        assert not any(leftovers.values()), leftovers


def reference_head_terms(
    policy, value, prediction, critic_loss_weight, state, next_state, action, reward, done, weights
):
    """ヘッドの損失の基準。PyTorch のヘッドを、JAX 版の ``head_terms`` と同じ順でつないだもの。"""
    with torch.no_grad():
        next_gamma_actions = policy.get_gamma_actions(next_state)
        next_q = value.gamma_values(next_state, next_gamma_actions)
    prediction_loss, prediction_info, intrinsic = prediction.compute_loss(
        state, action, next_state, next_gamma_actions[:, -1]
    )
    reward = reward + intrinsic.view(-1, 1)
    target = value.compute_target_value(next_q, reward, done)
    critic_loss, critic_info, td_error = value.compute_critic_loss(state, action, target, weights)
    actor_loss, actor_info = policy.compute_actor_loss(state, action, value_head=value)
    info = {**critic_info, **actor_info, **prediction_info}
    loss = critic_loss_weight * critic_loss + actor_loss + prediction_loss
    return loss, info, td_error, intrinsic


def jax_draws(key, hc: dict, B: int, state_dim: int) -> FixedRandom:
    """``head_terms`` が ``key`` から引く乱数を、同じ鍵の分け方で引き直したもの。"""
    G = len(hc["multi_gammas"]) + 1
    A = hc["action_dim"]
    k_next, k_pred, k_actor = jax.random.split(key, 3)
    randn, randn_like, rand, rand_like = [], [], [], []
    if hc["policy_kind"] == "meanflow":
        randn.append(jax.random.normal(k_next, (B * G, A)))
    elif hc["policy_kind"] == "tanh":
        randn_like.append(jax.random.normal(k_next, (B * G, A)))
    else:
        raise AssertionError(hc["policy_kind"])
    if hc["prediction_kind"] == "meanflow":
        k_time, k_noise, k_start = jax.random.split(k_pred, 3)
        tokens = (B, state_dim // hc["pred_token_dim"], hc["pred_token_dim"])
        randn.append(jax.random.normal(k_time, (B, 2)))
        randn_like += [jax.random.normal(k_noise, tokens), jax.random.normal(k_start, tokens)]
    elif hc["prediction_kind"] == "latent_td":
        pass
    else:
        raise AssertionError(hc["prediction_kind"])
    if hc["policy_kind"] == "meanflow":
        k_action, k_time, k_noise, k_end = jax.random.split(k_actor, 4)
        randn.append(jax.random.normal(k_action, (B * G, A)))
        rand.append(jax.random.uniform(k_time, (B * G, 1)))
        rand_like.append(jax.random.uniform(k_end, (B * G, 1)))
        randn_like.append(jax.random.normal(k_noise, (B * G, A)))
    elif hc["policy_kind"] == "tanh":
        randn_like.append(jax.random.normal(k_actor, (B * G, A)))
    else:
        raise AssertionError(hc["policy_kind"])
    return FixedRandom(randn, randn_like, rand, rand_like)


def report_tree(name: str, ref_tree, out_tree) -> float:
    """木の葉をすべて並べた 1 本のベクトルどうしの相対誤差。"""
    ref = np.concatenate([np.asarray(x, np.float64).ravel() for x in jax.tree.leaves(ref_tree)])
    out = np.concatenate([np.asarray(x, np.float64).ravel() for x in jax.tree.leaves(out_tree)])
    return report(name, ref, out)


def reference_head(classes: dict, head_config, gamma: float, multi_gammas: list[float]):
    """config の kind が表す PyTorch の参照実装のヘッドを、config の残りの値で作る関数。"""
    kwargs = OmegaConf.to_container(head_config, resolve=True)
    return functools.partial(
        classes[kwargs.pop("kind")], gamma=gamma, multi_gammas=multi_gammas, **kwargs
    )


def check_heads(overrides: list[str]) -> None:
    """ヘッドとエンコーダの学習する部分。PyTorch の重みを乱してから写し、状態の作り方と、同じ乱数での
    ヘッドの損失（損失、記録、TD 誤差、全パラメータと状態についての勾配、進めたヘッドの状態）を比べる。"""
    from jax_vla_reference.encoder import ReferenceEncoder
    from jax_vla_reference.policy_head import MeanFlowPolicy, TanhPolicy, _gamma_features
    from jax_vla_reference.prediction_head import LatentTDPredictionHead, MeanFlowPredictionHead
    from jax_vla_reference.value_head import (
        ActionValueHead,
        HypersphericalActionValueHead,
        TokenActionValueHead,
    )

    from vla_streaming_rl.jax_vla import heads, network

    POLICY_HEADS = {"meanflow": MeanFlowPolicy, "tanh": TanhPolicy}
    VALUE_HEADS = {
        "token": TokenActionValueHead,
        "mlp": ActionValueHead,
        "hyperspherical": HypersphericalActionValueHead,
    }
    PREDICTION_HEADS = {"meanflow": MeanFlowPredictionHead, "latent_td": LatentTDPredictionHead}

    torch.set_float32_matmul_precision("highest")
    jax.config.update("jax_default_matmul_precision", "highest")
    cfg = compose_config(["agent=vla", "env=car_racing", *overrides])
    action_dim = 3
    hc = network.head_config(cfg, action_dim)
    encoder = ReferenceEncoder(
        image_shapes=[(3, 96, 96)],
        action_dim=action_dim,
        vla_config=cfg.vla,
        use_lora_gdn=False,
        device="cuda",
    )
    state_dim = encoder.output_dim
    policy = reference_head(POLICY_HEADS, cfg.policy_head, hc["gamma"], hc["multi_gammas"])(
        state_dim=state_dim, action_dim=action_dim, token_dim=encoder.token_dim
    ).cuda()
    value = reference_head(VALUE_HEADS, cfg.value_head, hc["gamma"], hc["multi_gammas"])(
        in_channels=state_dim, action_dim=action_dim, token_dim=encoder.token_dim
    ).cuda()
    prediction_kwargs = OmegaConf.to_container(cfg.prediction_head, resolve=True)
    prediction = functools.partial(
        PREDICTION_HEADS[prediction_kwargs.pop("kind")], **prediction_kwargs
    )(state_dim=state_dim, action_dim=action_dim).cuda()
    torch.manual_seed(0)
    learned = [encoder.state_out_proj, encoder.token_mixer, policy, value, prediction]
    with torch.no_grad():
        for module in learned:
            for p in module.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        encoder.token_position.add_(torch.randn_like(encoder.token_position) * 0.05)
        if hc["prediction_kind"] == "latent_td":
            # 目標の予測器を予測器と別の値にして、指数移動平均の進め方も比べる
            for name, online in prediction.predictor.named_parameters():
                prediction.target_predictor.get_buffer(name).add_(torch.randn_like(online) * 0.05)
    enc_p = {
        "state_out_proj": linear_params(encoder.state_out_proj),
        "token_position": to_jax(encoder.token_position[0]),
        "token_mixer": [spatial_params(b) for b in encoder.token_mixer],
    }

    def read_value(t):
        return to_jax(t.tensor[0]) if isinstance(t, First) else to_jax(t)

    def read_grad(t):
        if isinstance(t, First):
            return to_jax(t.tensor.grad[0])
        return jnp.zeros(t.shape) if t.grad is None else to_jax(t.grad)

    policy_t, policy_stats_t = policy_tensors(policy, hc["policy_kind"])
    value_t, value_stats_t = value_tensors(value, hc["value_kind"])
    prediction_t, prediction_stats_t = prediction_tensors(prediction, hc["prediction_kind"])
    params = {
        "policy": torch_tree(policy_t, read_value),
        "value": torch_tree(value_t, read_value),
        "prediction": torch_tree(prediction_t, read_value),
    }
    stats = {
        "policy": torch_tree(policy_stats_t, read_value),
        "value": torch_tree(value_stats_t, read_value),
        "prediction": torch_tree(prediction_stats_t, read_value),
    }

    B = 4
    g = torch.Generator(device="cuda").manual_seed(1)

    def observation():
        image = torch.randn(
            B, encoder.num_positions, encoder.vlm_hidden_size, device="cuda", generator=g
        )
        actions = torch.rand(B, action_dim, device="cuda", generator=g) * 2 - 1
        rewards = torch.randn(B, 1, device="cuda", generator=g)
        scalar = torch.rand(B, SCALAR_OBS_DIM, device="cuda", generator=g) * 100
        return image, actions, rewards, scalar

    frequencies = jnp.asarray(
        network.scalar_frequencies(
            hc["token_dim"], cfg.vla.scalar_min_period, cfg.vla.scalar_max_period
        )
    )
    report("scalar frequencies", encoder.scalar_frequencies.cpu().numpy(), np.asarray(frequencies))
    features = jnp.asarray(heads.gamma_features(hc["gamma"], hc["multi_gammas"]))
    report(
        "gamma features",
        _gamma_features(64, hc["gamma"], hc["multi_gammas"]).numpy(),
        np.asarray(features),
    )
    states = []
    for name in ("state", "next state"):
        image, actions, rewards, scalar = observation()
        with torch.no_grad():
            ref_state = encoder.to_state(image, actions, rewards, scalar)
        out_state = network.to_state(
            enc_p, frequencies, to_jax(image), to_jax(actions), to_jax(rewards), to_jax(scalar), hc
        )
        report(f"to_state ({name})", ref_state.cpu().numpy(), np.asarray(out_state))
        states.append(ref_state)
    state_t = states[0].clone().requires_grad_(True)
    next_state_t = states[1]
    action_t = torch.rand(B, action_dim, device="cuda", generator=g) * 2 - 1
    reward_t = torch.randn(B, 1, device="cuda", generator=g)
    done_t = (torch.rand(B, 1, device="cuda", generator=g) < 0.3).float()
    weights_t = torch.rand(B, device="cuda", generator=g)

    key = jax.random.PRNGKey(7)

    def loss_fn(params, state):
        loss, info, td_error, new_stats = network.head_terms(
            params,
            stats,
            key,
            features,
            state,
            to_jax(next_state_t),
            to_jax(action_t),
            to_jax(reward_t),
            to_jax(done_t),
            to_jax(weights_t),
            hc,
        )
        return loss, (info, td_error, new_stats)

    (out_loss, (out_info, out_td, out_stats)), out_grads = jax.value_and_grad(
        loss_fn, argnums=(0, 1), has_aux=True
    )(params, to_jax(state_t))

    with jax_draws(key, hc, B, state_dim):
        ref_loss, ref_info, ref_td, _ = reference_head_terms(
            policy,
            value,
            prediction,
            cfg.critic_loss_weight,
            state_t,
            next_state_t,
            action_t,
            reward_t,
            done_t,
            weights_t,
        )
    ref_loss.backward()

    report("loss", ref_loss.item(), float(out_loss))
    report("td error", ref_td.cpu().numpy(), np.asarray(out_td))
    for name in sorted(ref_info):
        report(f"info {name}", ref_info[name], float(out_info[f"losses/{name}"]))
    missing = sorted({f"losses/{name}" for name in ref_info} ^ set(out_info))
    assert not missing, missing
    report("gradient: state", state_t.grad.cpu().numpy(), np.asarray(out_grads[1]))
    for name, tensors in (("policy", policy_t), ("value", value_t), ("prediction", prediction_t)):
        report_tree(f"gradient: {name}", torch_tree(tensors, read_grad), out_grads[0][name])
    # 状態のバッファには代入で差し替わるものがあるので、読み直す
    for name, tensors in (
        ("policy", policy_tensors(policy, hc["policy_kind"])[1]),
        ("value", value_tensors(value, hc["value_kind"])[1]),
        ("prediction", prediction_tensors(prediction, hc["prediction_kind"])[1]),
    ):
        if jax.tree.leaves(tensors):
            report_tree(f"new stats: {name}", torch_tree(tensors, read_value), out_stats[name])

    # 推論の記録（1 サンプル）
    with torch.no_grad():
        value.eval()
        logits = value(states[0][:1], action_t[:1]).output
        ref_report = value.value_report(logits)
    out_report = heads.value_report(logits[0].cpu().numpy(), value.value_ranges.cpu().numpy(), hc)
    assert sorted(ref_report) == sorted(out_report), (sorted(ref_report), sorted(out_report))
    for name in sorted(ref_report):
        report(f"value report {name}", ref_report[name], out_report[name])

    # SparseInit: 出力のユニットごとに、入力の sparsity の割合がちょうど 0 になること
    for kind, sparsity, init in (
        ("policy", hc["policy_sparsity"], heads.init_policy),
        ("value", cfg.sparsity if hc["value_kind"] != "hyperspherical" else 0.0, heads.init_value),
    ):
        fc_in = init(jax.random.PRNGKey(0), state_dim, action_dim, hc)[0]
        if "fc_in" in fc_in:
            w = np.asarray(fc_in["fc_in"]["w"])
            zeros = (w == 0).sum(1)
            print(
                f"{kind} fc_in zeros per unit: {zeros.min()}..{zeros.max()} "
                f"(expected {int(sparsity * w.shape[1])} of {w.shape[1]})"
            )


def check_lora(steps: int) -> None:
    """LoRA 付きの GDN の層 1 つを、長さの違うステップで読み続け、出力・状態・RTRL の感度・LoRA の B の
    勾配（感度との縮約を含む）を LoRAGDNLayer と比べる。"""
    from jax_vla_reference.lora_gdn import LORA_TARGETS, LoRAGDNLayer

    from vla_streaming_rl.jax_vla import lora_gdn
    from vla_streaming_rl.jax_vla.encoder import pad_length
    from vla_streaming_rl.vlm_backbone import load_model

    torch.set_float32_matmul_precision("highest")
    jax.config.update("jax_default_matmul_precision", "highest")
    cfg = compose_config(["agent=vla", "env=car_racing"])
    vlm, _ = load_model(model_id=cfg.vla.model_id, load_in_4bit=False, device=torch.device("cuda"))
    index = 20
    hf_layer = vlm.model.language_model.layers[index]
    rank, alpha = cfg.vla.gdn_lora_rank, cfg.vla.gdn_lora_alpha
    torch.manual_seed(0)
    layer = LoRAGDNLayer(hf_layer, LORA_TARGETS, rank, alpha, False)
    with torch.no_grad():
        for p in layer.lora_B.values():
            p.normal_(0.0, 0.02)
    attention = hf_layer.linear_attn
    tw_layer = {
        "ln_in": to_jax(hf_layer.input_layernorm.weight),
        "qkv": to_jax(attention.in_proj_qkv.weight),
        "conv": to_jax(attention.conv1d.weight[:, 0]),
        "z": to_jax(attention.in_proj_z.weight),
        "a": to_jax(attention.in_proj_a.weight),
        "b": to_jax(attention.in_proj_b.weight),
        "A_log": to_jax(attention.A_log),
        "dt_bias": to_jax(attention.dt_bias),
        "onorm": to_jax(attention.norm.weight),
        "out": to_jax(attention.out_proj.weight),
        "ln_post": to_jax(hf_layer.post_attention_layernorm.weight),
        "gate": to_jax(hf_layer.mlp.gate_proj.weight),
        "up": to_jax(hf_layer.mlp.up_proj.weight),
        "down": to_jax(hf_layer.mlp.down_proj.weight),
    }
    base = lora_gdn.load_base(tw_layer)
    frozen = {t: to_jax(layer.lora_A_weight(t)) for t in lora_gdn.RECURRENT_TARGETS}
    params = {
        "A": {
            t: to_jax(layer.lora_A[t]) for t in LORA_TARGETS if t not in lora_gdn.RECURRENT_TARGETS
        },
        "B": {t: to_jax(layer.lora_B[t]) for t in LORA_TARGETS},
    }
    scale = alpha / rank
    S, h = lora_gdn.init_state(base)
    trace = lora_gdn.init_trace(base, rank)
    S_t = torch.zeros(1, *S.shape, device="cuda")
    h_t = torch.zeros(1, *h.shape, device="cuda")

    def jax_step(params, S, h, trace, x, valid, length):
        y, S_next, h_next, aux = lora_gdn.forward(
            base, frozen, params, scale, x, valid, length, S, h, trace
        )
        return y, S_next, h_next, lora_gdn.advance_trace(base, frozen, scale, trace, aux, S, valid)

    def jax_loss(params, S, h, trace, x, valid, length, w):
        y = lora_gdn.forward(base, frozen, params, scale, x, valid, length, S, h, trace)[0]
        return jnp.sum(y * w)

    step_fn = jax.jit(jax_step)
    grad_fn = jax.jit(jax.grad(jax_loss))
    rng = np.random.default_rng(0)
    for step in range(steps):
        length = int(rng.integers(40, 140))
        x_t = torch.randn(1, length, layer.hidden_size, device="cuda") * 0.5
        w_t = torch.randn(1, length, layer.hidden_size, device="cuda")
        L = pad_length(length)
        x = jnp.zeros((L, layer.hidden_size)).at[:length].set(to_jax(x_t[0]))
        w = jnp.zeros((L, layer.hidden_size)).at[:length].set(to_jax(w_t[0]))
        valid = jnp.arange(L) < length
        n = jnp.asarray(length, jnp.int32)
        grads = grad_fn(params, S, h, trace, x, valid, n, w)
        y, S, h, trace = step_fn(params, S, h, trace, x, valid, n)
        layer.zero_grad()
        y_t, S_t, h_t = layer(
            x_t, torch.ones(1, length, dtype=torch.bool, device="cuda"), S_t, h_t, True
        )
        (y_t * w_t).sum().backward()
        print(f"--- step {step} length {length}")
        report("layer output", y_t[0].detach().cpu().numpy(), np.asarray(y[:length]))
        report("state S", S_t[0].cpu().numpy(), np.asarray(S))
        report("conv inputs h", h_t[0].cpu().numpy(), np.asarray(h))
        for target in lora_gdn.RECURRENT_TARGETS:
            report(
                f"trace {target}", layer.trace[target][0].cpu().numpy(), np.asarray(trace[target])
            )
        for target in LORA_TARGETS:
            report(
                f"grad B {target}",
                layer.lora_B[target].grad.cpu().numpy(),
                np.asarray(grads["B"][target]),
            )


def main():
    args = parse_args()
    jax.config.update("jax_default_matmul_precision", "default")
    if args.part == "encoder":
        check_encoder(args.steps, args.window, args.overrides)
    elif args.part == "heads":
        check_heads(args.overrides)
    elif args.part == "lora":
        check_lora(args.steps)
    else:
        raise AssertionError(args.part)


if __name__ == "__main__":
    main()
