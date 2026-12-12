# SPDX-License-Identifier: MIT
"""JAX 版の VLA（src/vla_streaming_rl/jax_vla）が PyTorch 版と同じ計算をしているかを確かめる。

- encoder: CarRacing の観測を流し、凍結した Qwen3.5 が返す画像のトークンの表現を VLMEncoder と比べる
- heads: ヘッドの重みを PyTorch から写し、決定的な部分（状態、価値、方策、MeanFlow の速度）を比べる
- lora: LoRA 付きの GDN の層の出力と RTRL の感度を LoRAGDNLayer と比べる

    uv run python scripts/check_jax_vla.py --part encoder --steps 24 --window 4
"""

import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["encoder", "heads", "lora"], required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--window", type=int, required=True, help="encoder: stream_window_steps")
    return parser.parse_args()


from vla_streaming_rl.script_setup import setup_runtime

setup_runtime()

import sys

import jax
import jax.numpy as jnp
import numpy as np
import torch
from hydra import compose, initialize_config_dir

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


def check_encoder(steps: int, window: int) -> None:
    from vla_streaming_rl.jax_vla.encoder import StreamEncoder
    from vla_streaming_rl.networks.modules.vlm_encoder import VLMEncoder

    cfg = compose_config(["agent=vla", "env=car_racing", f"vla.stream_window_steps={window}"])
    env = make_env(cfg.env_id, cfg.env_factory, result_dir=None, seed=0)
    names = image_obs_names(env.observation_space)
    shapes = [env.observation_space[name].shape for name in names]
    torch_encoder = VLMEncoder(
        image_shapes=shapes,
        action_dim=env.action_space.shape[0],
        vla_config=cfg.vla,
        use_lora_gdn=False,
        device="cuda",
    )
    # bf16 どうしの差は丸めで大きくなるので、fp32 の PyTorch 版を参照にして、PyTorch（bf16）と
    # JAX（bf16）の参照からの外れ方を比べる
    torch_encoder32 = VLMEncoder(
        image_shapes=shapes,
        action_dim=env.action_space.shape[0],
        vla_config=cfg.vla,
        use_lora_gdn=False,
        device="cuda",
    )
    torch_encoder32.vlm.float()
    jax_encoder = StreamEncoder(
        model_id=cfg.vla.model_id,
        image_shapes=shapes,
        image_layer_start=cfg.vla.image_layer_start,
        image_layer_stop=cfg.vla.image_layer_stop,
        lora_start=None,
        stream_window_steps=cfg.vla.stream_window_steps,
        max_step_tokens=192,
        max_prompt_tokens=128,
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


def check_heads() -> None:
    """ヘッドとエンコーダの学習する部分。PyTorch の重みを乱してから写し、決定的な計算を比べる。"""
    import hydra

    from vla_streaming_rl.jax_vla import heads, network
    from vla_streaming_rl.networks.modules.policy_head import _gamma_features
    from vla_streaming_rl.networks.modules.vlm_encoder import VLMEncoder

    torch.set_float32_matmul_precision("highest")
    jax.config.update("jax_default_matmul_precision", "highest")
    cfg = compose_config(["agent=vla_jax", "env=car_racing"])
    action_dim = 3
    hc = network.head_config(cfg, action_dim)
    encoder = VLMEncoder(
        image_shapes=[(3, 96, 96)],
        action_dim=action_dim,
        vla_config=cfg.vla,
        use_lora_gdn=False,
        device="cuda",
    )
    state_dim = encoder.output_dim
    policy = hydra.utils.instantiate(cfg.policy_head)(
        state_dim=state_dim, action_dim=action_dim, token_dim=encoder.token_dim
    ).cuda()
    value = hydra.utils.instantiate(cfg.value_head)(
        in_channels=state_dim, action_dim=action_dim, token_dim=encoder.token_dim
    ).cuda()
    prediction = hydra.utils.instantiate(cfg.prediction_head)(
        state_dim=state_dim, action_dim=action_dim
    ).cuda()
    torch.manual_seed(0)
    learned = [encoder.state_out_proj, encoder.token_mixer, policy, value, prediction]
    with torch.no_grad():
        for module in learned:
            for p in module.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        encoder.token_position.add_(torch.randn_like(encoder.token_position) * 0.05)
    enc_p = {
        "state_out_proj": linear_params(encoder.state_out_proj),
        "token_position": to_jax(encoder.token_position[0]),
        "token_mixer": [spatial_params(b) for b in encoder.token_mixer],
    }
    policy_p = {
        "fc_in": linear_params(policy.fc_in),
        "fc_mid": [simba_params(b) for b in policy.fc_mid],
        "fc_out": linear_params(policy.fc_out),
        "t1": linear_params(policy.t_embedder.mlp[0]),
        "t2": linear_params(policy.t_embedder.mlp[2]),
    }
    value_p = {
        "fc_in": linear_params(value.fc_in),
        "fc_mid": [simba_params(b) for b in value.fc_mid],
        "fc_out": linear_params(value.fc_out),
        "token_position": to_jax(value.token_position[0]),
        "token_mixer": [spatial_params(b) for b in value.token_mixer],
    }
    pred_p = {
        "state_in": linear_params(prediction.state_in),
        "target_in": linear_params(prediction.target_in),
        "state_position": to_jax(prediction.state_position[0]),
        "target_position": to_jax(prediction.target_position[0]),
        "cond1": linear_params(prediction.condition[0]),
        "cond2": linear_params(prediction.condition[2]),
        "blocks": [timm_params(b) for b in prediction.blocks],
        "norm": linear_params(prediction.norm),
        "out_u": linear_params(prediction.out_u),
        "out_v": linear_params(prediction.out_v),
    }

    B = 3
    g = torch.Generator(device="cuda").manual_seed(1)
    image = torch.randn(
        B, encoder.num_positions, encoder.vlm_hidden_size, device="cuda", generator=g
    )
    actions = torch.rand(B, action_dim, device="cuda", generator=g) * 2 - 1
    rewards = torch.randn(B, 1, device="cuda", generator=g)
    scalar = torch.rand(B, SCALAR_OBS_DIM, device="cuda", generator=g) * 100
    frequencies = jnp.asarray(
        network.scalar_frequencies(
            hc["token_dim"], cfg.vla.scalar_min_period, cfg.vla.scalar_max_period
        )
    )
    report("scalar frequencies", encoder.scalar_frequencies.cpu().numpy(), np.asarray(frequencies))
    with torch.no_grad():
        ref_state = encoder.to_state(image, actions, rewards, scalar)
    state = network.to_state(
        enc_p, frequencies, to_jax(image), to_jax(actions), to_jax(rewards), to_jax(scalar), hc
    )
    report("to_state", ref_state.cpu().numpy(), np.asarray(state))

    features = jnp.asarray(heads.gamma_features(hc["gamma"], hc["multi_gammas"]))
    report(
        "gamma features",
        _gamma_features(64, hc["gamma"], hc["multi_gammas"]).numpy(),
        np.asarray(features),
    )
    t = torch.rand(B, device="cuda", generator=g)
    gf = policy.gamma_features[-1:].expand(B, -1)
    with torch.no_grad():
        ref = policy(actions, t, ref_state, gf).output
    out = heads.policy_forward(
        policy_p, to_jax(actions), to_jax(t), to_jax(t), to_jax(ref_state), to_jax(gf), hc
    )
    report("policy forward", ref.cpu().numpy(), np.asarray(out))

    meanflow_cfg = compose_config(["agent=vla_jax", "env=car_racing", "policy_head=meanflow"])
    meanflow_hc = network.head_config(meanflow_cfg, action_dim)
    meanflow = hydra.utils.instantiate(meanflow_cfg.policy_head)(
        state_dim=state_dim, action_dim=action_dim, token_dim=encoder.token_dim
    ).cuda()
    with torch.no_grad():
        for p in meanflow.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    meanflow_p = {
        "fc_in": linear_params(meanflow.fc_in),
        "fc_mid": [simba_params(b) for b in meanflow.fc_mid],
        "fc_out": linear_params(meanflow.fc_out),
        "t1": linear_params(meanflow.t_embedder.mlp[0]),
        "t2": linear_params(meanflow.t_embedder.mlp[2]),
        "i1": linear_params(meanflow.interval_embedder.mlp[0]),
        "i2": linear_params(meanflow.interval_embedder.mlp[2]),
    }
    t_end = t + torch.rand(B, device="cuda", generator=g) * (1 - t)
    with torch.no_grad():
        ref = meanflow(actions, t, t_end, ref_state, gf).output
    out = heads.policy_forward(
        meanflow_p,
        to_jax(actions),
        to_jax(t),
        to_jax(t_end),
        to_jax(ref_state),
        to_jax(gf),
        meanflow_hc,
    )
    report("meanflow policy forward", ref.cpu().numpy(), np.asarray(out))

    with torch.no_grad():
        ref = value(ref_state, actions).output[..., 0]
        ref_gamma = value.gamma_values(ref_state, actions[:, None])
    report(
        "value forward",
        ref.cpu().numpy(),
        np.asarray(heads.value_forward(value_p, to_jax(ref_state), to_jax(actions), hc)),
    )
    report(
        "gamma values",
        ref_gamma.cpu().numpy(),
        np.asarray(heads.gamma_values(value_p, to_jax(ref_state), to_jax(actions[:, None]), hc)),
    )
    # 価値の行動についての勾配（DACER の目標に使う）
    a = actions.clone().requires_grad_(True)
    ref_grad = torch.autograd.grad(value(ref_state, a).output.sum(), a)[0]
    out_grad = jax.grad(lambda x: heads.value_forward(value_p, to_jax(ref_state), x, hc).sum())(
        to_jax(actions)
    )
    report("value action gradient", ref_grad.cpu().numpy(), np.asarray(out_grad))

    n = prediction.tokens_num
    tokens = ref_state.view(B, n, -1)
    noisy = torch.randn_like(tokens)
    tt = torch.rand(B, device="cuda", generator=g)
    rr = tt * torch.rand(B, device="cuda", generator=g)
    with torch.no_grad():
        ref_u, ref_v = prediction._velocities(tokens, actions, noisy, tt, rr)
    u, v = heads.velocities(
        pred_p, to_jax(tokens), to_jax(actions), to_jax(noisy), to_jax(tt), to_jax(rr), hc
    )
    report("meanflow u", ref_u.cpu().numpy(), np.asarray(u))
    report("meanflow v", ref_v.cpu().numpy(), np.asarray(v))
    _, ref_dudt = torch.func.jvp(
        lambda z_, t_, r_: prediction._velocities(tokens, actions, z_, t_, r_)[0],
        (noisy, tt, rr),
        (ref_v, torch.ones_like(tt), torch.zeros_like(rr)),
    )
    _, dudt = jax.jvp(
        lambda z_, t_, r_: heads.velocities(
            pred_p, to_jax(tokens), to_jax(actions), z_, t_, r_, hc
        )[0],
        (to_jax(noisy), to_jax(tt), to_jax(rr)),
        (to_jax(ref_v), jnp.ones(B), jnp.zeros(B)),
    )
    report("meanflow du/dt", ref_dudt.detach().cpu().numpy(), np.asarray(dudt))

    # critic の損失の、状態とパラメータについての勾配
    target = torch.randn(B, 1, device="cuda", generator=g)
    weights = torch.rand(B, device="cuda", generator=g)
    s = ref_state.clone().requires_grad_(True)
    value.zero_grad()
    loss, _, td = value.compute_critic_loss(s, actions, target, weights)
    loss.backward()

    def critic(vp, st):
        return heads.critic_loss(vp, st, to_jax(actions), to_jax(target), to_jax(weights), hc)[0]

    out_loss = critic(value_p, to_jax(ref_state))
    grads = jax.grad(critic, argnums=(0, 1))(value_p, to_jax(ref_state))
    report("critic loss", loss.item(), float(out_loss))
    report("critic loss state gradient", s.grad.cpu().numpy(), np.asarray(grads[1]))
    report(
        "critic loss fc_in gradient",
        value.fc_in.weight.grad.cpu().numpy(),
        np.asarray(grads[0]["fc_in"]["w"]),
    )
    report(
        "critic loss mixer gradient",
        value.token_mixer[0].attn.query.weight.grad.cpu().numpy(),
        np.asarray(grads[0]["token_mixer"][0]["query"]["w"]),
    )


def check_lora(steps: int) -> None:
    """LoRA 付きの GDN の層 1 つを、長さの違うステップで読み続け、出力・状態・RTRL の感度・LoRA の B の
    勾配（感度との縮約を含む）を LoRAGDNLayer と比べる。"""
    from vla_streaming_rl.jax_vla import lora_gdn
    from vla_streaming_rl.jax_vla.encoder import pad_length
    from vla_streaming_rl.networks.modules.lora_gdn import LORA_TARGETS, LoRAGDNLayer
    from vla_streaming_rl.networks.modules.vlm_backbone import load_model

    torch.set_float32_matmul_precision("highest")
    jax.config.update("jax_default_matmul_precision", "highest")
    cfg = compose_config(["agent=vla_jax", "env=car_racing"])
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
        check_encoder(args.steps, args.window)
    elif args.part == "heads":
        check_heads()
    elif args.part == "lora":
        check_lora(args.steps)
    else:
        raise AssertionError(args.part)


if __name__ == "__main__":
    main()
