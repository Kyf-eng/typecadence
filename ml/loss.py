"""FP32 Bivariate Log-Normal Mixture NLL loss with uniform dequantization and entropy regularization."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_LOG_2PI = math.log(2.0 * math.pi)
_HALF_LOG_2PI = 0.5 * _LOG_2PI


def bivariate_lognormal_mdn_loss(
    mdn_params: torch.Tensor,
    iki_ms: torch.Tensor,
    dwell_ms: torch.Tensor,
    valid_mask: torch.Tensor,
    iki_valid_mask: torch.Tensor,
    dequantize: bool = False,
    lambda_ent: float = 0.0,
    h_min: float = 1.2,
) -> dict[str, torch.Tensor]:
    """Compute exact FP32 Bivariate Log-Normal Mixture NLL.

    Args:
        mdn_params: [B, L, 48] parameterized MDN parameters (log_pi, mu_I, mu_D, sigma_I, sigma_D, rho)
        iki_ms: [B, L] target Down-Down interval in ms
        dwell_ms: [B, L] target key hold duration in ms
        valid_mask: [B, L] bool/float mask excluding <PAD> steps
        iki_valid_mask: [B, L] bool/float mask indicating valid IKI (False at segment start t=0)
        dequantize: add i.i.d. U(-0.5, +0.5) ms jitter during training
        lambda_ent: weight for early-training component usage entropy penalty
        h_min: entropy floor in nats
    """
    params = mdn_params.float().reshape(*mdn_params.shape[:-1], 8, 6)
    log_pi = params[..., 0]
    mu_i = params[..., 1]
    mu_d = params[..., 2]
    sigma_i = params[..., 3]
    sigma_d = params[..., 4]
    rho = params[..., 5]

    iki_t = iki_ms.float()
    dwell_t = dwell_ms.float()
    if dequantize:
        iki_t = iki_t + (torch.rand_like(iki_t) - 0.5)
        dwell_t = dwell_t + (torch.rand_like(dwell_t) - 0.5)

    iki_t = iki_t.clamp(min=1.0)
    dwell_t = dwell_t.clamp(min=1.0)
    y_i = torch.log(iki_t).unsqueeze(-1)  # [B, L, 1]
    y_d = torch.log(dwell_t).unsqueeze(-1)  # [B, L, 1]

    z_i = (y_i - mu_i) / sigma_i
    z_d = (y_d - mu_d) / sigma_d
    eta = (1.0 - rho * rho).clamp(min=0.2775)

    quad = (z_i * z_i - 2.0 * rho * z_i * z_d + z_d * z_d) / (2.0 * eta)
    log_n2 = -_LOG_2PI - torch.log(sigma_i) - torch.log(sigma_d) - 0.5 * torch.log(eta) - quad

    log_n1_i = -_HALF_LOG_2PI - torch.log(sigma_i) - 0.5 * (z_i * z_i)
    log_n1_d = -_HALF_LOG_2PI - torch.log(sigma_d) - 0.5 * (z_d * z_d)

    nll_joint_step = -torch.logsumexp(log_pi + log_n2, dim=-1)
    nll_i_step = -torch.logsumexp(log_pi + log_n1_i, dim=-1)
    nll_d_step = -torch.logsumexp(log_pi + log_n1_d, dim=-1)

    valid = valid_mask.bool()
    iki_valid = iki_valid_mask.bool() & valid

    # Supervise joint (iki, dwell) when IKI is valid, and marginal dwell at segment start t=0.
    step_nll = torch.where(iki_valid, nll_joint_step, nll_d_step)
    valid_f = valid.float()
    denom = valid_f.sum().clamp(min=1.0)
    nll = (step_nll * valid_f).sum() / denom

    iki_f = iki_valid.float()
    iki_denom = iki_f.sum().clamp(min=1.0)
    nll_joint_mean = (nll_joint_step * iki_f).sum() / iki_denom
    nll_i_mean = (nll_i_step * iki_f).sum() / iki_denom
    nll_d_mean = (nll_d_step * valid_f).sum() / denom

    probs_pi = torch.exp(log_pi)  # [B, L, 8]
    pi_sum = (probs_pi * valid_f.unsqueeze(-1)).sum(dim=(0, 1))
    pi_bar = pi_sum / denom
    pi_bar = pi_bar.clamp(min=1e-8)
    entropy_pi = -(pi_bar * torch.log(pi_bar)).sum()

    if lambda_ent > 0.0:
        ent_penalty = lambda_ent * F.relu(h_min - entropy_pi)
    else:
        ent_penalty = torch.zeros((), device=mdn_params.device, dtype=torch.float32)

    total_loss = nll + ent_penalty
    return {
        "loss": total_loss,
        "nll": nll,
        "nll_joint": nll_joint_mean,
        "nll_iki": nll_i_mean,
        "nll_dwell": nll_d_mean,
        "entropy_pi": entropy_pi,
        "entropy_penalty": ent_penalty,
        "per_step_nll": step_nll,
        "per_step_nll_joint": nll_joint_step,
        "per_step_nll_iki": nll_i_step,
        "per_step_nll_dwell": nll_d_step,
    }
