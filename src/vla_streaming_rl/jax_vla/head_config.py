# SPDX-License-Identifier: MIT
"""config の value_head / prediction_head から、ヘッドの計算が使う値を集める。どのエージェントのネットワークも共有する。"""

from omegaconf import DictConfig

VALUE_KINDS = ("mlp", "hyperspherical")
PREDICTION_KINDS = ("meanflow", "latent_td")


def value_config(value: DictConfig) -> dict:
    kind = value.kind
    assert kind in VALUE_KINDS, kind
    assert value.num_bins >= 1, value.num_bins
    cfg = {
        "value_kind": kind,
        "value_hidden_dim": value.hidden_dim,
        "value_block_num": value.block_num,
        "num_bins": value.num_bins,
        "value_detach_state": bool(value.detach_state),
    }
    if kind == "mlp":
        cfg["value_sparsity"] = float(value.sparsity)
    elif kind == "hyperspherical":
        pass
    else:
        assert False, kind
    return cfg


def prediction_config(prediction: DictConfig, token_dim: int) -> dict:
    kind = prediction.kind
    assert kind in PREDICTION_KINDS, kind
    cfg = {
        "prediction_kind": kind,
        "intrinsic_reward_weight": float(prediction.intrinsic_reward_weight),
    }
    if kind == "meanflow":
        assert prediction.token_dim == token_dim, (prediction.token_dim, token_dim)
        cfg.update(
            {
                "pred_token_dim": prediction.token_dim,
                "pred_width": prediction.width,
                "pred_block_num": prediction.block_num,
                "pred_heads": prediction.heads,
                "time_mu": float(prediction.time_mu),
                "time_sigma": float(prediction.time_sigma),
                "adaptive_c": float(prediction.adaptive_c),
                "pred_loss_weight": float(prediction.loss_weight),
            }
        )
    elif kind == "latent_td":
        pred_gammas = [float(g) for g in prediction.gammas]
        assert len(pred_gammas) >= 1 and all(0.0 <= g < 1.0 for g in pred_gammas), pred_gammas
        cfg.update(
            {
                "pred_hidden_dim": prediction.predictor_hidden_dim,
                "pred_block_num": prediction.predictor_block_num,
                "detach_predictor": bool(prediction.detach_predictor),
                "pred_gammas": pred_gammas,
                "td_loss_weight": float(prediction.td_loss_weight),
                "idm_loss_weight": float(prediction.idm_loss_weight),
            }
        )
    else:
        assert False, kind
    return cfg
