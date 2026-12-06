"""Truncated Bivariate Log-Normal sampler, Mulberry32 PRNG, guardrails, and timing constraints."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch

from ml.features import CompiledSpec, clamp

_U32_INC = np.uint32(0x6D2B79F5)
_U32_1 = np.uint32(1)
_U32_7 = np.uint32(7)
_U32_14 = np.uint32(14)
_U32_15 = np.uint32(15)
_U32_61 = np.uint32(61)


class Mulberry32:
    """Bit-exact Python mirror of TypeScript's Mulberry32 PRNG."""

    def __init__(self, seed: int = 0) -> None:
        self.state = int(seed) & 0xFFFFFFFF

    @staticmethod
    def _imul(a: int, b: int) -> int:
        return ((a * b) & 0xFFFFFFFF)

    def random(self) -> float:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = self._imul(self.state ^ (self.state >> 15), 1 | self.state)
        t = (t + self._imul(t ^ (t >> 7), 61 | t)) ^ t
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0


def _sample_truncated_standard_normal(rng: Mulberry32, z_clip: float) -> float:
    for _ in range(8):
        u1 = max(1e-7, rng.random())
        u2 = rng.random()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        if -z_clip <= z <= z_clip:
            return z
    return clamp(z, -z_clip, z_clip)


def sample_mdn_step(
    mdn_params: np.ndarray | Sequence[float],
    boundary_id: int,
    is_phrase_revision_bs: float | int,
    consec_bs: int,
    target_wpm: float,
    rng: Mulberry32,
    spec: CompiledSpec,
    task_mode: str = "compose",
    temperature_pi: float | None = None,
    temperature_sigma: float | None = None,
    max_pause_ms: float | None = None,
) -> tuple[float, float]:
    """Sample (iki_ms, dwell_ms) per Spec Section 3.3 using Mulberry32 + context guardrails."""
    sd = spec.raw["sampler_defaults"]
    tau_pi = float(
        temperature_pi
        if temperature_pi is not None
        else (sd["tau_pi_copy"] if task_mode == "copy" else sd["tau_pi_compose"])
    )
    tau_sigma = float(temperature_sigma if temperature_sigma is not None else sd["tau_sigma"])
    p_min = float(sd["p_min"])
    z_clip = float(sd["z_clip"])
    pause_cap = float(max_pause_ms if max_pause_ms is not None else sd["max_pause_ms"])

    num_comp = int(spec.raw["mdn"]["num_components"])
    tau_pi = max(1e-3, tau_pi)

    scaled = [float(mdn_params[k * 6]) / tau_pi for k in range(num_comp)]
    max_logit = max(scaled)
    exps = [math.exp(v - max_logit) for v in scaled]
    denom = sum(exps)
    probs = [e / denom for e in exps]

    pruned = [p if p >= p_min else 0.0 for p in probs]
    pruned_sum = sum(pruned)
    if pruned_sum <= 0.0:
        best_k = max(range(num_comp), key=lambda k: probs[k])
        pruned = [1.0 if k == best_k else 0.0 for k in range(num_comp)]
    else:
        pruned = [p / pruned_sum for p in pruned]

    r = rng.random()
    acc = 0.0
    chosen_k = num_comp - 1
    for k in range(num_comp):
        acc += pruned[k]
        if r <= acc:
            chosen_k = k
            break

    base = chosen_k * 6
    mu_i = float(mdn_params[base + 1])
    mu_d = float(mdn_params[base + 2])
    sigma_i = float(mdn_params[base + 3])
    sigma_d = float(mdn_params[base + 4])
    rho = float(mdn_params[base + 5])

    z1 = _sample_truncated_standard_normal(rng, z_clip)
    z2 = _sample_truncated_standard_normal(rng, z_clip)

    log_iki = mu_i + tau_sigma * sigma_i * z1
    log_dwell = mu_d + tau_sigma * sigma_d * (rho * z1 + math.sqrt(max(0.0, 1.0 - rho * rho)) * z2)

    iki_raw = math.exp(log_iki)
    dwell_raw = math.exp(log_dwell)

    dwell_ms = clamp(dwell_raw, float(sd["dwell_min_ms"]), float(sd["dwell_max_ms"]))

    clamped_wpm = clamp(float(target_wpm), float(spec.norm["wpm_min"]), float(spec.norm["wpm_max"]))
    ref_iki = float(spec.norm["wpm_ms_num"]) / clamped_wpm

    if consec_bs >= 2:
        iki_cap = float(sd["bs_repeat_iki_cap_ms"])
    elif boundary_id in (3, 4) or float(is_phrase_revision_bs) >= 0.5:
        iki_cap = pause_cap
    elif boundary_id in (1, 5, 6) or consec_bs == 1:
        iki_cap = max(float(sd["boundary_iki_cap_min_ms"]), float(sd["boundary_iki_cap_mult"]) * ref_iki)
    else:
        iki_cap = max(float(sd["default_iki_cap_min_ms"]), float(sd["default_iki_cap_mult"]) * ref_iki)

    iki_ms = clamp(iki_raw, float(sd["iki_min_ms"]), iki_cap)
    return iki_ms, dwell_ms


@torch.no_grad()
def sample_mdn_batch_torch(
    mdn_params: torch.Tensor,
    tau_pi: float = 0.90,
    tau_sigma: float = 0.85,
    p_min: float = 0.02,
    z_clip: float = 2.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized PyTorch sampling for Stage 2 Two-Pass Parallel Self-Conditioning."""
    params = mdn_params.float().reshape(*mdn_params.shape[:-1], 8, 6)
    log_pi = params[..., 0] / max(1e-3, tau_pi)
    probs = torch.softmax(log_pi, dim=-1)

    pruned = torch.where(probs >= p_min, probs, torch.zeros_like(probs))
    pruned_sum = pruned.sum(dim=-1, keepdim=True)
    argmax_mask = torch.nn.functional.one_hot(probs.argmax(dim=-1), num_classes=8).float()
    probs_safe = torch.where(pruned_sum > 0.0, pruned / pruned_sum.clamp(min=1e-12), argmax_mask)

    flat_probs = probs_safe.reshape(-1, 8)
    chosen = torch.multinomial(flat_probs, num_samples=1).reshape(*params.shape[:-2], 1)

    gathered = torch.gather(
        params,
        dim=-2,
        index=chosen.unsqueeze(-1).expand(*chosen.shape, 6),
    ).squeeze(-2)

    mu_i = gathered[..., 1]
    mu_d = gathered[..., 2]
    sigma_i = gathered[..., 3]
    sigma_d = gathered[..., 4]
    rho = gathered[..., 5]

    z1 = torch.randn_like(mu_i).clamp(-z_clip, z_clip)
    z2 = torch.randn_like(mu_d).clamp(-z_clip, z_clip)

    log_iki = mu_i + tau_sigma * sigma_i * z1
    log_dwell = mu_d + tau_sigma * sigma_d * (rho * z1 + torch.sqrt((1.0 - rho * rho).clamp(min=0.0)) * z2)

    iki = torch.exp(log_iki).clamp(20.0, 6000.0)
    dwell = torch.exp(log_dwell).clamp(25.0, 350.0)
    return iki, dwell


def enforce_timing_constraints_py(
    key_ids: Sequence[int],
    is_shifted: Sequence[int | float],
    iki_ms: Sequence[float],
    dwell_ms: Sequence[float],
    modifier_gap_ms: int = 6,
) -> tuple[list[int], list[int]]:
    """Mirror src/rhythm.ts enforceTimingConstraints exactly."""
    n = len(key_ids)
    if n != len(is_shifted) or n != len(iki_ms) or n != len(dwell_ms):
        raise ValueError("Timing constraint input length mismatch")

    ikis = [max(1, round(x)) if math.isfinite(x) else 1 for x in iki_ms]
    dwells = [max(1, round(x)) if math.isfinite(x) else 1 for x in dwell_ms]

    for i in range(n - 1):
        sh_curr = 1 if float(is_shifted[i]) >= 0.5 else 0
        sh_next = 1 if float(is_shifted[i + 1]) >= 0.5 else 0
        if sh_curr != sh_next or int(key_ids[i]) == int(key_ids[i + 1]):
            if ikis[i + 1] < modifier_gap_ms + 1:
                ikis[i + 1] = modifier_gap_ms + 1
            dwells[i] = max(1, min(dwells[i], ikis[i + 1] - modifier_gap_ms))

    return ikis, dwells


@torch.no_grad()
def rollout_sequence_pytorch(
    model,
    cat_ids: np.ndarray,
    cont_static: np.ndarray,
    target_wpm: float,
    task_mode: str,
    seed: int,
    spec: CompiledSpec,
    device: torch.device | str = "cpu",
    enforce_constraints: bool = True,
) -> dict[str, object]:
    """Autoregressive KV-cache rollout matching ONNX/TS runtime state transitions."""
    model.eval()
    dev = torch.device(device)
    n_steps = int(cat_ids.shape[0])
    norm = spec.norm

    w = model.infer_window
    past_k = torch.zeros((model.n_layers, 1, model.n_heads, w, model.head_dim), dtype=torch.float32, device=dev)
    past_v = torch.zeros((model.n_layers, 1, model.n_heads, w, model.head_dim), dtype=torch.float32, device=dev)
    attn_mask = torch.full((1, 1, 1, w + 1), -1e4, dtype=torch.float32, device=dev)
    attn_mask[0, 0, 0, w] = 0.0

    clamped_wpm = clamp(float(target_wpm), float(norm["wpm_min"]), float(norm["wpm_max"]))
    target_log_wpm = math.log(clamped_wpm / float(norm["wpm_ref"]))
    ema = (math.log(float(norm["wpm_ms_num"]) / clamped_wpm) - float(norm["iki_log_mean"])) / float(norm["iki_log_std"])

    rng = Mulberry32(seed)
    prev_log_iki = 0.0
    prev_log_dwell = 0.0
    prev_rollover = 0.0
    prev_dwell_ms = 0.0
    consec_bs = 0
    bs_key_id = spec.key_to_id["Backspace"]

    raw_ikis: list[float] = []
    raw_dwells: list[float] = []

    for t in range(n_steps):
        cont_row = cont_static[t].astype(np.float32, copy=True)
        cont_row[22] = target_log_wpm
        cont_row[24] = prev_log_iki
        cont_row[25] = prev_log_dwell
        cont_row[26] = prev_rollover
        cont_row[27] = ema

        cat_t = torch.from_numpy(cat_ids[t : t + 1].astype(np.int64)).to(dev)
        cont_t = torch.from_numpy(cont_row.reshape(1, 28)).to(dev)

        mdn_t, past_k, past_v = model.forward_step(cat_t, cont_t, past_k, past_v, attn_mask)
        mdn_np = mdn_t.squeeze(0).cpu().numpy()

        kid = int(cat_ids[t, 0])
        if kid == bs_key_id:
            consec_bs += 1
        else:
            consec_bs = 0

        iki_t, dwell_t = sample_mdn_step(
            mdn_np,
            boundary_id=int(cat_ids[t, 10]),
            is_phrase_revision_bs=float(cont_row[21]),
            consec_bs=consec_bs,
            target_wpm=clamped_wpm,
            rng=rng,
            spec=spec,
            task_mode=task_mode,
        )
        raw_ikis.append(iki_t)
        raw_dwells.append(dwell_t)

        prev_log_iki = (math.log(clamp(iki_t, float(norm["iki_min"]), float(norm["iki_max"]))) - float(norm["iki_log_mean"])) / float(norm["iki_log_std"])
        prev_log_dwell = (math.log(clamp(dwell_t, float(norm["dwell_min"]), float(norm["dwell_max"]))) - float(norm["dwell_log_mean"])) / float(norm["dwell_log_std"])
        prev_rollover = 1.0 if (t >= 1 and prev_dwell_ms > iki_t) else 0.0
        ema = float(norm["ema_decay"]) * ema + float(norm["ema_alpha"]) * prev_log_iki
        prev_dwell_ms = dwell_t

        if t < w:
            attn_mask[0, 0, 0, (w - 1) - t] = 0.0

    if enforce_constraints:
        final_ikis, final_dwells = enforce_timing_constraints_py(
            cat_ids[:, 0].tolist(),
            cont_static[:, 11].tolist(),
            raw_ikis,
            raw_dwells,
        )
    else:
        final_ikis = [max(1, round(x)) for x in raw_ikis]
        final_dwells = [max(1, round(x)) for x in raw_dwells]

    return {
        "raw_iki_ms": raw_ikis,
        "raw_dwell_ms": raw_dwells,
        "iki_ms": final_ikis,
        "dwell_ms": final_dwells,
    }


def _mulberry32_next_batch(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Advance uint32 Mulberry32 states in-place-compatible uint32 arithmetic matching scalar Mulberry32."""
    with np.errstate(over="ignore"):
        next_state = state + _U32_INC
        t = (next_state ^ (next_state >> _U32_15)) * (_U32_1 | next_state)
        t = (t + (t ^ (t >> _U32_7)) * (_U32_61 | t)) ^ t
    floats = (t ^ (t >> _U32_14)).astype(np.float64) / 4294967296.0
    return next_state, floats


def _sample_truncated_standard_normal_batch(state: np.ndarray, z_clip: float) -> np.ndarray:
    """Vectorized rejection sampler advancing each sequence's Mulberry32 state bit-identically to scalar."""
    n = int(state.shape[0])
    z = np.zeros((n,), dtype=np.float64)
    if n == 0:
        return z
    todo = np.ones((n,), dtype=bool)
    two_pi = 2.0 * math.pi
    for _ in range(8):
        active_idx = np.flatnonzero(todo)
        if active_idx.size == 0:
            break
        sub_state = state[active_idx]
        sub_state, u1 = _mulberry32_next_batch(sub_state)
        sub_state, u2 = _mulberry32_next_batch(sub_state)
        state[active_idx] = sub_state
        u1 = np.maximum(1e-7, u1)
        z_try = np.sqrt(-2.0 * np.log(u1)) * np.cos(two_pi * u2)
        z[active_idx] = z_try
        accepted = (z_try >= -z_clip) & (z_try <= z_clip)
        todo[active_idx[accepted]] = False
    return np.clip(z, -z_clip, z_clip)


@torch.no_grad()
def rollout_sequences_batched_pytorch(
    model,
    sequences: Sequence[dict[str, Any]],
    seeds: Sequence[int],
    spec: CompiledSpec,
    device: torch.device | str = "cpu",
    batch_size: int = 512,
    enforce_constraints: bool = True,
    target_wpm_override: float | None = None,
    task_mode_override: str | None = None,
) -> list[dict[str, object]]:
    """Batched length-sorted KV-cache rollout matching rollout_sequence_pytorch step-by-step."""
    total = len(sequences)
    if len(seeds) != total:
        raise ValueError("seeds length must match sequences length")
    if total == 0:
        return []

    model.eval()
    dev = torch.device(device)
    norm = spec.norm
    sd = spec.raw["sampler_defaults"]
    task_vocab = spec.raw["task_mode_vocab"]

    tau_pi_copy = float(sd["tau_pi_copy"])
    tau_pi_compose = float(sd["tau_pi_compose"])
    tau_sigma = float(sd["tau_sigma"])
    p_min = float(sd["p_min"])
    z_clip = float(sd["z_clip"])
    pause_cap = float(sd["max_pause_ms"])
    num_comp = int(spec.raw["mdn"]["num_components"])

    dwell_min_ms = float(sd["dwell_min_ms"])
    dwell_max_ms = float(sd["dwell_max_ms"])
    iki_min_ms = float(sd["iki_min_ms"])
    bs_repeat_cap = float(sd["bs_repeat_iki_cap_ms"])
    boundary_cap_min = float(sd["boundary_iki_cap_min_ms"])
    boundary_cap_mult = float(sd["boundary_iki_cap_mult"])
    default_cap_min = float(sd["default_iki_cap_min_ms"])
    default_cap_mult = float(sd["default_iki_cap_mult"])

    wpm_min = float(norm["wpm_min"])
    wpm_max = float(norm["wpm_max"])
    wpm_ref = float(norm["wpm_ref"])
    wpm_ms_num = float(norm["wpm_ms_num"])
    iki_min = float(norm["iki_min"])
    iki_max = float(norm["iki_max"])
    dwell_min = float(norm["dwell_min"])
    dwell_max = float(norm["dwell_max"])
    iki_log_mean = float(norm["iki_log_mean"])
    iki_log_std = float(norm["iki_log_std"])
    dwell_log_mean = float(norm["dwell_log_mean"])
    dwell_log_std = float(norm["dwell_log_std"])
    ema_decay = float(norm["ema_decay"])
    ema_alpha = float(norm["ema_alpha"])

    bs_key_id = spec.key_to_id["Backspace"]
    w = model.infer_window
    eye_comp = np.eye(num_comp, dtype=np.float64)

    lengths_all = [int(s["cat_ids"].shape[0]) for s in sequences]
    order = sorted(range(total), key=lambda idx: lengths_all[idx], reverse=True)
    results: list[dict[str, object] | None] = [None] * total
    chunk_size = max(1, int(batch_size))

    for start in range(0, total, chunk_size):
        raw_chunk = order[start : start + chunk_size]
        chunk: list[int] = []
        for idx in raw_chunk:
            if lengths_all[idx] > 0:
                chunk.append(idx)
            else:
                results[idx] = {"raw_iki_ms": [], "raw_dwell_ms": [], "iki_ms": [], "dwell_ms": []}
        if not chunk:
            continue

        bsz = len(chunk)
        chunk_lens = np.array([lengths_all[idx] for idx in chunk], dtype=np.int64)
        max_len = int(chunk_lens[0])

        cat_pad = np.zeros((bsz, max_len, 12), dtype=np.int64)
        cont_pad = np.zeros((bsz, max_len, 28), dtype=np.float32)
        clamped_wpm = np.empty((bsz,), dtype=np.float64)
        ema = np.empty((bsz,), dtype=np.float64)
        tau_pi_vec = np.empty((bsz,), dtype=np.float64)

        for b, orig_i in enumerate(chunk):
            seq = sequences[orig_i]
            seq_len = int(chunk_lens[b])
            cat_pad[b, :seq_len] = seq["cat_ids"]
            cont_pad[b, :seq_len] = seq["cont_feats"]

            raw_wpm = float(target_wpm_override) if target_wpm_override is not None else float(seq["active_wpm"])
            cwpm = clamp(raw_wpm, wpm_min, wpm_max)
            tlog_wpm = math.log(cwpm / wpm_ref)
            clamped_wpm[b] = cwpm
            ema[b] = (math.log(wpm_ms_num / cwpm) - iki_log_mean) / iki_log_std
            cont_pad[b, :seq_len, 22] = np.float32(tlog_wpm)

            tm = task_mode_override if task_mode_override is not None else task_vocab[int(seq["task_mode"])]
            tau_pi_vec[b] = max(1e-3, tau_pi_copy if tm == "copy" else tau_pi_compose)

        kid_seq = cat_pad[:, :, 0]
        bd_seq = cat_pad[:, :, 10]
        rev_bs_seq = cont_pad[:, :, 21] >= 0.5

        cat_gpu = torch.from_numpy(cat_pad).to(dev)
        cont_gpu = torch.from_numpy(cont_pad).to(dev)

        past_k = torch.zeros((model.n_layers, bsz, model.n_heads, w, model.head_dim), dtype=torch.float32, device=dev)
        past_v = torch.zeros((model.n_layers, bsz, model.n_heads, w, model.head_dim), dtype=torch.float32, device=dev)
        attn_mask = torch.full((bsz, 1, 1, w + 1), -1e4, dtype=torch.float32, device=dev)
        attn_mask[:, 0, 0, w] = 0.0

        rng_state = np.array([int(seeds[orig_i]) & 0xFFFFFFFF for orig_i in chunk], dtype=np.uint32)
        prev_log_iki = np.zeros((bsz,), dtype=np.float64)
        prev_log_dwell = np.zeros((bsz,), dtype=np.float64)
        prev_rollover = np.zeros((bsz,), dtype=np.float64)
        prev_dwell_ms = np.zeros((bsz,), dtype=np.float64)
        consec_bs = np.zeros((bsz,), dtype=np.int64)
        ref_iki = wpm_ms_num / clamped_wpm

        raw_iki_mat = np.zeros((bsz, max_len), dtype=np.float64)
        raw_dwell_mat = np.zeros((bsz, max_len), dtype=np.float64)
        hist_buf = np.empty((bsz, 4), dtype=np.float32)
        active_b = bsz

        for t in range(max_len):
            while active_b > 0 and chunk_lens[active_b - 1] <= t:
                active_b -= 1
            if active_b < past_k.shape[1]:
                past_k = past_k[:, :active_b]
                past_v = past_v[:, :active_b]
                attn_mask = attn_mask[:active_b]
                rng_state = rng_state[:active_b]
                prev_log_iki = prev_log_iki[:active_b]
                prev_log_dwell = prev_log_dwell[:active_b]
                prev_rollover = prev_rollover[:active_b]
                prev_dwell_ms = prev_dwell_ms[:active_b]
                consec_bs = consec_bs[:active_b]
                ema = ema[:active_b]
                ref_iki = ref_iki[:active_b]
                tau_pi_vec = tau_pi_vec[:active_b]
                hist_buf = hist_buf[:active_b]

            hist_buf[:, 0] = prev_log_iki.astype(np.float32)
            hist_buf[:, 1] = prev_log_dwell.astype(np.float32)
            hist_buf[:, 2] = prev_rollover.astype(np.float32)
            hist_buf[:, 3] = ema.astype(np.float32)
            cont_gpu[:active_b, t, 24:28] = torch.from_numpy(hist_buf).to(dev)

            mdn_t, past_k, past_v = model.forward_step(
                cat_gpu[:active_b, t, :],
                cont_gpu[:active_b, t, :],
                past_k,
                past_v,
                attn_mask,
            )
            mdn_np = mdn_t.detach().cpu().numpy().astype(np.float64, copy=False).reshape(active_b, num_comp, 6)

            is_bs = kid_seq[:active_b, t] == bs_key_id
            consec_bs = np.where(is_bs, consec_bs + 1, 0)

            scaled = mdn_np[:, :, 0] / tau_pi_vec[:, None]
            max_logit = np.max(scaled, axis=-1, keepdims=True)
            exps = np.exp(scaled - max_logit)
            probs = exps / np.sum(exps, axis=-1, keepdims=True)

            pruned = np.where(probs >= p_min, probs, 0.0)
            pruned_sum = np.sum(pruned, axis=-1, keepdims=True)
            best_k = np.argmax(probs, axis=-1)
            norm_probs = np.where(
                pruned_sum > 0.0,
                pruned / np.where(pruned_sum > 0.0, pruned_sum, 1.0),
                eye_comp[best_k],
            )

            rng_state, r = _mulberry32_next_batch(rng_state)
            cdf = np.cumsum(norm_probs, axis=-1)
            hit = cdf >= r[:, None]
            chosen_k = np.where(hit.any(axis=1), hit.argmax(axis=1), num_comp - 1)

            chosen = mdn_np[np.arange(active_b), chosen_k]
            mu_i = chosen[:, 1]
            mu_d = chosen[:, 2]
            sigma_i = chosen[:, 3]
            sigma_d = chosen[:, 4]
            rho = chosen[:, 5]

            z1 = _sample_truncated_standard_normal_batch(rng_state, z_clip)
            z2 = _sample_truncated_standard_normal_batch(rng_state, z_clip)

            log_iki = mu_i + tau_sigma * sigma_i * z1
            log_dwell = mu_d + tau_sigma * sigma_d * (
                rho * z1 + np.sqrt(np.maximum(0.0, 1.0 - rho * rho)) * z2
            )

            dwell_t = np.clip(np.exp(log_dwell), dwell_min_ms, dwell_max_ms)

            bd = bd_seq[:active_b, t]
            is_rev = rev_bs_seq[:active_b, t]
            default_caps = np.maximum(default_cap_min, default_cap_mult * ref_iki)
            bound_caps = np.maximum(boundary_cap_min, boundary_cap_mult * ref_iki)
            iki_cap = np.where(
                consec_bs >= 2,
                bs_repeat_cap,
                np.where(
                    (bd == 3) | (bd == 4) | is_rev,
                    pause_cap,
                    np.where((bd == 1) | (bd == 5) | (bd == 6) | (consec_bs == 1), bound_caps, default_caps),
                ),
            )
            iki_t = np.clip(np.exp(log_iki), iki_min_ms, iki_cap)

            raw_iki_mat[:active_b, t] = iki_t
            raw_dwell_mat[:active_b, t] = dwell_t

            prev_log_iki = (np.log(np.clip(iki_t, iki_min, iki_max)) - iki_log_mean) / iki_log_std
            prev_log_dwell = (np.log(np.clip(dwell_t, dwell_min, dwell_max)) - dwell_log_mean) / dwell_log_std
            if t >= 1:
                prev_rollover = np.where(prev_dwell_ms > iki_t, 1.0, 0.0)
            else:
                prev_rollover.fill(0.0)
            ema = ema_decay * ema + ema_alpha * prev_log_iki
            prev_dwell_ms = dwell_t

            if t < w:
                attn_mask[:, 0, 0, (w - 1) - t] = 0.0

        for b, orig_i in enumerate(chunk):
            seq_len = int(chunk_lens[b])
            raw_ikis = raw_iki_mat[b, :seq_len].tolist()
            raw_dwells = raw_dwell_mat[b, :seq_len].tolist()
            if enforce_constraints:
                final_ikis, final_dwells = enforce_timing_constraints_py(
                    kid_seq[b, :seq_len].tolist(),
                    cont_pad[b, :seq_len, 11].tolist(),
                    raw_ikis,
                    raw_dwells,
                )
            else:
                final_ikis = [max(1, round(x)) for x in raw_ikis]
                final_dwells = [max(1, round(x)) for x in raw_dwells]
            results[orig_i] = {
                "raw_iki_ms": raw_ikis,
                "raw_dwell_ms": raw_dwells,
                "iki_ms": final_ikis,
                "dwell_ms": final_dwells,
            }

    return [r for r in results if r is not None]
