"""Offline 6-group benchmark evaluator: Human vs RhythmGPT-1M vs HeuristicRhythmProvider."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr, wasserstein_distance

from ml.etl.common import compute_active_wpm
from ml.features import CompiledSpec, load_model_spec, reconstruct_steps_from_tensors
from ml.loss import bivariate_lognormal_mdn_loss
from ml.model import RhythmGPT1M
from ml.sampler import rollout_sequences_batched_pytorch
from ml.train import ShardSequenceDataset

ROOT = Path(__file__).resolve().parents[1]


def _safe_quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "p10": float(np.percentile(arr, 10)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def _acf(vals: list[float], lag: int) -> float | None:
    if len(vals) <= lag + 2:
        return None
    a = np.asarray(vals[:-lag], dtype=np.float64)
    b = np.asarray(vals[lag:], dtype=np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def summarize_trajectories(
    sequences: list[dict[str, Any]],
    ikis_list: list[np.ndarray],
    dwells_list: list[np.ndarray],
    raw_ikis_list: list[np.ndarray] | None = None,
    raw_dwells_list: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute Groups 2, 3, 4, 5 metrics over a set of sequences and timings."""
    valid_ikis: list[float] = []
    valid_dwells: list[float] = []

    legal_ro_count = 0
    legal_ro_total = 0
    illegal_ro_count = 0
    illegal_ro_total = 0

    sfb_ikis: list[float] = []
    same_hand_ikis: list[float] = []
    alt_hand_ikis: list[float] = []
    sfb_ro: list[int] = []
    same_hand_ro: list[int] = []
    alt_hand_ro: list[int] = []

    word_mid_ikis: list[float] = []
    word_start_ikis: list[float] = []
    after_sent_ikis: list[float] = []

    resid_series: list[float] = []
    bs_by_run: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    post_bs_ikis: list[float] = []

    for idx, seq in enumerate(sequences):
        cat_raw = seq["cat_ids"]
        cont_raw = seq["cont_feats"]
        iv_raw = seq["iki_valid"]
        ikis_raw = ikis_list[idx]
        dwells_raw = dwells_list[idx]
        raw_ikis_raw = raw_ikis_list[idx] if raw_ikis_list is not None else ikis_raw
        raw_dwells_raw = raw_dwells_list[idx] if raw_dwells_list is not None else dwells_raw

        cat = cat_raw.tolist() if isinstance(cat_raw, np.ndarray) else cat_raw
        cont = cont_raw.tolist() if isinstance(cont_raw, np.ndarray) else cont_raw
        iki_valid = iv_raw.tolist() if isinstance(iv_raw, np.ndarray) else iv_raw
        ikis = ikis_raw.tolist() if isinstance(ikis_raw, np.ndarray) else ikis_raw
        dwells = dwells_raw.tolist() if isinstance(dwells_raw, np.ndarray) else dwells_raw
        raw_ikis = raw_ikis_raw.tolist() if isinstance(raw_ikis_raw, np.ndarray) else raw_ikis_raw
        raw_dwells = raw_dwells_raw.tolist() if isinstance(raw_dwells_raw, np.ndarray) else raw_dwells_raw

        ref_iki = 12000.0 / max(20.0, min(180.0, float(seq["active_wpm"])))
        consec_bs = 0
        n = len(cat)

        for t in range(n):
            valid_dwells.append(float(dwells[t]))
            cat_t = cat[t]
            bd = int(cat_t[10])
            if bd == 0:
                consec_bs += 1
            else:
                consec_bs = 0

            if iki_valid[t] == 0:
                continue

            cont_t = cont[t]
            iki_v = float(ikis[t])
            valid_ikis.append(iki_v)
            resid_series.append(math.log(max(1.0, iki_v)) - math.log(ref_iki))

            if bd == 7:
                word_mid_ikis.append(iki_v)
            elif bd == 6:
                word_start_ikis.append(iki_v)
            elif bd in (3, 4):
                after_sent_ikis.append(iki_v)

            if bd == 0:
                bs_by_run[min(4, consec_bs)].append(iki_v)
            if float(cont_t[19]) >= 0.5:
                post_bs_ikis.append(iki_v)

            if t > 0:
                same_hand = float(cont_t[5]) >= 0.5
                same_finger = float(cont_t[7]) >= 0.5
                same_key = float(cont_t[9]) >= 0.5
                shift_chg = float(cont_t[12]) >= 0.5
                hid = int(cat_t[3])
                phid = int(cat_t[4])

                ro_final = 1 if float(dwells[t - 1]) > iki_v else 0
                if shift_chg or same_key:
                    illegal_ro_total += 1
                    if float(raw_dwells[t - 1]) > float(raw_ikis[t]) - 6.0:
                        illegal_ro_count += 1
                else:
                    legal_ro_total += 1
                    legal_ro_count += ro_final

                if same_finger:
                    sfb_ikis.append(iki_v)
                    sfb_ro.append(ro_final)
                elif same_hand:
                    same_hand_ikis.append(iki_v)
                    same_hand_ro.append(ro_final)
                elif hid in (1, 2) and phid in (1, 2) and hid != phid:
                    alt_hand_ikis.append(iki_v)
                    alt_hand_ro.append(ro_final)

    med = lambda xs: float(np.median(xs)) if xs else None
    word_mid_p50 = med(word_mid_ikis)
    after_sent_p50 = med(after_sent_ikis)
    word_start_p50 = med(word_start_ikis)

    iki_arr = np.asarray(valid_ikis, dtype=np.float64) if valid_ikis else np.array([], dtype=np.float64)
    p_gt_1s = float(np.mean(iki_arr > 1000.0)) if iki_arr.size else None
    p_gt_2s = float(np.mean(iki_arr > 2000.0)) if iki_arr.size else None

    bs1 = med(bs_by_run[1])
    bs3 = med(bs_by_run[3])
    bs_slope = math.log(bs3 / bs1) if (bs1 and bs3 and bs1 > 0 and bs3 > 0) else None

    return {
        "iki_quantiles": _safe_quantiles(valid_ikis),
        "dwell_quantiles": _safe_quantiles(valid_dwells),
        "log_iki_samples": [math.log(max(1.0, x)) for x in valid_ikis],
        "log_dwell_samples": [math.log(max(1.0, x)) for x in valid_dwells],
        "legal_ror": (legal_ro_count / legal_ro_total) if legal_ro_total else None,
        "pre_constraint_illegal_ror": (illegal_ro_count / illegal_ro_total) if illegal_ro_total else None,
        "sfb_median_iki": med(sfb_ikis),
        "same_hand_median_iki": med(same_hand_ikis),
        "alt_hand_median_iki": med(alt_hand_ikis),
        "sfb_ror": float(np.mean(sfb_ro)) if sfb_ro else None,
        "same_hand_ror": float(np.mean(same_hand_ro)) if same_hand_ro else None,
        "alt_hand_ror": float(np.mean(alt_hand_ro)) if alt_hand_ro else None,
        "ratio_after_sent_to_word_mid": (after_sent_p50 / word_mid_p50) if (after_sent_p50 and word_mid_p50) else None,
        "ratio_word_start_to_word_mid": (word_start_p50 / word_mid_p50) if (word_start_p50 and word_mid_p50) else None,
        "p_iki_gt_1s": p_gt_1s,
        "p_iki_gt_2s": p_gt_2s,
        "acf1": _acf(resid_series, 1),
        "acf3": _acf(resid_series, 3),
        "bs_run_medians": {str(k): med(v) for k, v in bs_by_run.items()},
        "bs_slope_ln_3_over_1": bs_slope,
        "post_bs_median_iki": med(post_bs_ikis),
    }


def compare_distributions(human_summary: dict[str, Any], pred_summary: dict[str, Any]) -> dict[str, Any]:
    h_li = human_summary["log_iki_samples"]
    p_li = pred_summary["log_iki_samples"]
    h_ld = human_summary["log_dwell_samples"]
    p_ld = pred_summary["log_dwell_samples"]

    w1_iki = float(wasserstein_distance(h_li, p_li)) if (h_li and p_li) else None
    w1_dwell = float(wasserstein_distance(h_ld, p_ld)) if (h_ld and p_ld) else None

    q_err_iki = {}
    for q in ("p10", "p50", "p90", "p95", "p99"):
        hq = human_summary["iki_quantiles"].get(q)
        pq = pred_summary["iki_quantiles"].get(q)
        if hq and pq and hq > 0 and pq > 0:
            q_err_iki[q] = abs(math.log(pq) - math.log(hq))

    ror_diff = None
    if human_summary["legal_ror"] is not None and pred_summary["legal_ror"] is not None:
        ror_diff = abs(pred_summary["legal_ror"] - human_summary["legal_ror"])

    acf1_diff = None
    if human_summary["acf1"] is not None and pred_summary["acf1"] is not None:
        acf1_diff = abs(pred_summary["acf1"] - human_summary["acf1"])

    return {
        "w1_log_iki": w1_iki,
        "w1_log_dwell": w1_dwell,
        "quantile_log_abs_err_iki": q_err_iki,
        "abs_ror_diff": ror_diff,
        "abs_acf1_diff": acf1_diff,
    }


def _strip_raw_samples(summary: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in summary.items() if k not in ("log_iki_samples", "log_dwell_samples")}


@torch.no_grad()
def teacher_forcing_metrics(
    model: RhythmGPT1M,
    sequences: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float | None]:
    model.eval()
    totals: dict[str, float] = {
        "nll": 0.0,
        "nll_joint": 0.0,
        "nll_iki": 0.0,
        "nll_dwell": 0.0,
        "ms_nll_joint": 0.0,
        "word_mid_nll": 0.0,
        "sent_start_nll": 0.0,
        "bs_nll": 0.0,
    }
    counts: dict[str, float] = {k: 0.0 for k in totals}
    if not sequences:
        return {k: None for k in totals}

    step_bs = max(1, int(batch_size))
    order = sorted(range(len(sequences)), key=lambda idx: int(sequences[idx]["cat_ids"].shape[0]), reverse=True)

    for start in range(0, len(order), step_bs):
        chunk = [sequences[idx] for idx in order[start : start + step_bs]]
        max_len = max(int(s["cat_ids"].shape[0]) for s in chunk)
        if max_len <= 0:
            continue

        bsz = len(chunk)
        cat_pad = np.zeros((bsz, max_len, 12), dtype=np.int64)
        cont_pad = np.zeros((bsz, max_len, 28), dtype=np.float32)
        iki_pad = np.full((bsz, max_len), 100.0, dtype=np.float32)
        dwell_pad = np.full((bsz, max_len), 100.0, dtype=np.float32)
        valid_pad = np.zeros((bsz, max_len), dtype=bool)
        iki_valid_pad = np.zeros((bsz, max_len), dtype=bool)

        for b, seq in enumerate(chunk):
            seq_len = int(seq["cat_ids"].shape[0])
            if seq_len <= 0:
                continue
            cat_pad[b, :seq_len] = seq["cat_ids"]
            cont_pad[b, :seq_len] = seq["cont_feats"]
            iki_pad[b, :seq_len] = seq["iki_ms"]
            dwell_pad[b, :seq_len] = seq["dwell_ms"]
            valid_pad[b, :seq_len] = True
            iki_valid_pad[b, :seq_len] = seq["iki_valid"] != 0

        cat = torch.from_numpy(cat_pad).to(device)
        cont = torch.from_numpy(cont_pad).to(device)
        iki = torch.from_numpy(iki_pad).to(device)
        dwell = torch.from_numpy(dwell_pad).to(device)
        valid = torch.from_numpy(valid_pad).to(device)
        iki_valid = torch.from_numpy(iki_valid_pad).to(device)

        mdn = model.forward_train(cat, cont)
        out = bivariate_lognormal_mdn_loss(mdn, iki, dwell, valid, iki_valid, dequantize=False)

        step_nll = out["per_step_nll"]
        step_joint = out["per_step_nll_joint"]
        step_i = out["per_step_nll_iki"]
        step_d = out["per_step_nll_dwell"]
        bd = cat[:, :, 10]
        iv = valid & iki_valid

        n_tok = float(valid.sum().item())
        n_iv = float(iv.sum().item())
        if n_tok > 0:
            totals["nll"] += float(step_nll[valid].sum().item())
            counts["nll"] += n_tok
            totals["nll_dwell"] += float(step_d[valid].sum().item())
            counts["nll_dwell"] += n_tok
        if n_iv > 0:
            totals["nll_joint"] += float(step_joint[iv].sum().item())
            counts["nll_joint"] += n_iv
            totals["nll_iki"] += float(step_i[iv].sum().item())
            counts["nll_iki"] += n_iv
            ms_jac = torch.log(iki[iv].clamp(min=1.0)) + torch.log(dwell[iv].clamp(min=1.0))
            totals["ms_nll_joint"] += float((step_joint[iv] + ms_jac).sum().item())
            counts["ms_nll_joint"] += n_iv

        for key, mask in (
            ("word_mid_nll", valid & (bd == 7)),
            ("sent_start_nll", valid & ((bd == 3) | (bd == 4))),
            ("bs_nll", valid & (bd == 0)),
        ):
            m_cnt = float(mask.sum().item())
            if m_cnt > 0:
                totals[key] += float(step_nll[mask].sum().item())
                counts[key] += m_cnt

    return {k: (totals[k] / counts[k] if counts[k] > 0 else None) for k in totals}


def run_heuristic_node(
    sequences: list[dict[str, Any]],
    spec: CompiledSpec,
    seed: int,
    chunk_size: int = 500,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if not sequences:
        return [], []
    bundle_script = ROOT / "scripts" / "eval-heuristic.bundle.mjs"
    eval_script = bundle_script if bundle_script.exists() else (ROOT / "scripts" / "eval-heuristic.mjs")
    step_chunk = max(1, int(chunk_size))
    ikis: list[np.ndarray] = []
    dwells: list[np.ndarray] = []

    for start in range(0, len(sequences), step_chunk):
        chunk = sequences[start : start + step_chunk]
        payload = {
            "sequences": [
                {
                    "steps": reconstruct_steps_from_tensors(
                        s["cat_ids"], s["cont_feats"], spec, compact_before=True
                    ),
                    "target_wpm": float(s["active_wpm"]),
                    "seed": seed + start + i,
                }
                for i, s in enumerate(chunk)
            ]
        }
        proc = subprocess.run(
            ["node", str(eval_script)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
        )
        out = json.loads(proc.stdout)
        ikis.extend(np.asarray(r["iki_ms"], dtype=np.float32) for r in out["results"])
        dwells.extend(np.asarray(r["dwell_ms"], dtype=np.float32) for r in out["results"])
    return ikis, dwells


def evaluate_split_dataset(
    model: RhythmGPT1M,
    sequences: list[dict[str, Any]],
    spec: CompiledSpec,
    device: torch.device,
    seed: int,
    label: str,
    batch_size: int = 512,
) -> dict[str, Any]:
    if not sequences:
        return {"label": label, "num_sequences": 0}

    t0 = time.perf_counter()
    tf_bs = min(256, max(1, int(batch_size)))
    print(f"[eval] {label}: evaluating {len(sequences)} seqs (tf_bs={tf_bs}, rollout_bs={batch_size})...", file=sys.stderr, flush=True)
    tf = teacher_forcing_metrics(model, sequences, device, batch_size=tf_bs)

    human_ikis = [s["iki_ms"] for s in sequences]
    human_dwells = [s["dwell_ms"] for s in sequences]
    human_sum = summarize_trajectories(sequences, human_ikis, human_dwells)

    rollouts = rollout_sequences_batched_pytorch(
        model,
        sequences,
        seeds=[seed + i for i in range(len(sequences))],
        spec=spec,
        device=device,
        batch_size=batch_size,
        enforce_constraints=True,
    )
    model_ikis = [np.asarray(ro["iki_ms"], dtype=np.float32) for ro in rollouts]
    model_dwells = [np.asarray(ro["dwell_ms"], dtype=np.float32) for ro in rollouts]
    model_raw_ikis = [np.asarray(ro["raw_iki_ms"], dtype=np.float32) for ro in rollouts]
    model_raw_dwells = [np.asarray(ro["raw_dwell_ms"], dtype=np.float32) for ro in rollouts]

    model_sum = summarize_trajectories(
        sequences, model_ikis, model_dwells, model_raw_ikis, model_raw_dwells
    )
    heur_ikis, heur_dwells = run_heuristic_node(sequences, spec, seed)
    heur_sum = summarize_trajectories(sequences, heur_ikis, heur_dwells)
    elapsed = time.perf_counter() - t0
    print(f"[eval] {label}: finished {len(sequences)} seqs in {elapsed:.1f}s (val_nll={tf.get('nll'):.4f})", file=sys.stderr, flush=True)

    return {
        "label": label,
        "num_sequences": len(sequences),
        "num_tokens": int(sum(s["cat_ids"].shape[0] for s in sequences)),
        "teacher_forcing_nll": tf,
        "human": _strip_raw_samples(human_sum),
        "rhythm_gpt_1m": _strip_raw_samples(model_sum),
        "heuristic": _strip_raw_samples(heur_sum),
        "dist_vs_human_model": compare_distributions(human_sum, model_sum),
        "dist_vs_human_heuristic": compare_distributions(human_sum, heur_sum),
    }


def evaluate_speed_steering(
    model: RhythmGPT1M,
    sequences: list[dict[str, Any]],
    spec: CompiledSpec,
    device: torch.device,
    seed: int,
    batch_size: int = 512,
) -> dict[str, Any]:
    targets = [40.0, 60.0, 80.0, 100.0, 120.0]
    if not sequences:
        return {"targets": targets, "measured_active_wpm": {}}
    subset = sequences[: min(32, len(sequences))]
    print(f"[eval] Speed Steering: sweeping {len(targets)} WPM targets over {len(subset)} seqs...", file=sys.stderr, flush=True)
    measured: dict[str, float] = {}
    rel_errors: dict[str, float] = {}
    vals: list[float] = []

    for wpm in targets:
        rollouts = rollout_sequences_batched_pytorch(
            model,
            subset,
            seeds=[seed + int(wpm) + i for i in range(len(subset))],
            spec=spec,
            device=device,
            batch_size=batch_size,
            enforce_constraints=True,
            target_wpm_override=wpm,
            task_mode_override="compose",
        )
        valid_ikis: list[float] = []
        for s, ro in zip(subset, rollouts):
            ro_ikis = ro["iki_ms"]
            iv = s["iki_valid"]
            for t in range(len(ro_ikis)):
                if iv[t] != 0:
                    valid_ikis.append(float(ro_ikis[t]))
        obs_wpm = compute_active_wpm(valid_ikis, spec)
        key = str(int(wpm))
        measured[key] = round(obs_wpm, 2)
        rel_errors[key] = round(abs(obs_wpm - wpm) / wpm, 4)
        vals.append(obs_wpm)

    rho, _ = spearmanr(targets, vals)
    return {
        "targets": targets,
        "measured_active_wpm": measured,
        "relative_error": rel_errors,
        "spearman_rho": None if math.isnan(float(rho)) else round(float(rho), 4),
    }


def _load_sequences(data_dir: Path, split: str, task_mode: int | None, max_seqs: int | None) -> list[dict[str, Any]]:
    ds = ShardSequenceDataset(data_dir, split=split, task_mode_filter=task_mode, seq_len=256)
    limit = len(ds) if max_seqs is None else min(len(ds), max_seqs)
    return [ds[i] for i in range(limit)]


def format_markdown_report(report: dict[str, Any]) -> str:
    lines = ["# RhythmGPT-1M Offline Benchmark Report", ""]
    for key, sec in report.get("datasets", {}).items():
        if sec.get("num_sequences", 0) == 0:
            continue
        lines.append(f"## {sec['label']} (seqs={sec['num_sequences']}, tokens={sec['num_tokens']})")
        tf = sec["teacher_forcing_nll"]
        lines.append(f"- Teacher-Forcing NLL: total=`{tf.get('nll'):.4f}`, IKI=`{tf.get('nll_iki')}`, Dwell=`{tf.get('nll_dwell')}`")
        if "stage2_vs_stage1_nll_delta" in sec:
            s1_tf = sec.get("stage1_teacher_forcing_nll", {})
            d_nll = sec["stage2_vs_stage1_nll_delta"]
            lines.append(f"- Stage 1 Teacher-Forcing NLL: total=`{s1_tf.get('nll')}`, IKI=`{s1_tf.get('nll_iki')}`, Dwell=`{s1_tf.get('nll_dwell')}`")
            lines.append(f"- Stage 2 vs Stage 1 ΔNLL (positive=better): total=`{d_nll.get('nll')}`, IKI=`{d_nll.get('nll_iki')}`, Dwell=`{d_nll.get('nll_dwell')}`")
        dm = sec["dist_vs_human_model"]
        dh = sec["dist_vs_human_heuristic"]
        lines.append(f"- W1(ln IKI): model=`{dm.get('w1_log_iki')}` vs heuristic=`{dh.get('w1_log_iki')}`")
        lines.append(f"- W1(ln Dwell): model=`{dm.get('w1_log_dwell')}` vs heuristic=`{dh.get('w1_log_dwell')}`")
        lines.append(
            f"- Legal ROR: human=`{sec['human'].get('legal_ror')}` | model=`{sec['rhythm_gpt_1m'].get('legal_ror')}` | heuristic=`{sec['heuristic'].get('legal_ror')}`"
        )
        lines.append(
            f"- ACF@1: human=`{sec['human'].get('acf1')}` | model=`{sec['rhythm_gpt_1m'].get('acf1')}` | heuristic=`{sec['heuristic'].get('acf1')}`"
        )
        lines.append("")

    if "kupa_task2_vs_task1" in report:
        kt = report["kupa_task2_vs_task1"]
        lines.append("## KUPA Task 2 vs Task 1 Long-Pause Boost")
        lines.append(f"- Human P(iki>1s) ratio: `{kt.get('human_gt_1s_ratio')}` | Model ratio: `{kt.get('model_gt_1s_ratio')}`")
        lines.append("")

    st = report.get("speed_steering", {})
    if st.get("measured_active_wpm"):
        lines.append("## Speed Steering")
        lines.append(f"- Measured WPM: `{st['measured_active_wpm']}`")
        lines.append(f"- Relative Error: `{st['relative_error']}`")
        lines.append(f"- Spearman rho: `{st['spearman_rho']}`")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RhythmGPT-1M vs Human vs HeuristicRhythmProvider")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--stage1-ckpt", type=Path, default=None)
    parser.add_argument("--klicke-dir", type=Path, default=None)
    parser.add_argument("--kupa-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-seqs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--spec", type=Path, default=None)
    args = parser.parse_args()

    spec = load_model_spec(args.spec)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    model = RhythmGPT1M(spec=spec, dropout=0.0).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    datasets_report: dict[str, Any] = {}
    loaded_splits: dict[str, list[dict[str, Any]]] = {}
    k_seqs: list[dict[str, Any]] = []
    k1_seqs: list[dict[str, Any]] = []
    k2_seqs: list[dict[str, Any]] = []

    if args.klicke_dir and (args.klicke_dir / "manifest.json").exists():
        k_seqs = _load_sequences(args.klicke_dir, "test", None, args.max_seqs)
        loaded_splits["klicke_test"] = k_seqs
        datasets_report["klicke_test"] = evaluate_split_dataset(
            model, k_seqs, spec, device, args.seed, "KLiCKe Test", batch_size=args.batch_size
        )

    if args.kupa_dir and (args.kupa_dir / "manifest.json").exists():
        k1_seqs = _load_sequences(args.kupa_dir, "test", 0, args.max_seqs)
        k2_seqs = _load_sequences(args.kupa_dir, "test", 1, args.max_seqs)
        loaded_splits["kupa_task1_copy"] = k1_seqs
        loaded_splits["kupa_task2_compose"] = k2_seqs
        datasets_report["kupa_task1_copy"] = evaluate_split_dataset(
            model, k1_seqs, spec, device, args.seed + 1000, "KUPA Task 1 (Copy)", batch_size=args.batch_size
        )
        datasets_report["kupa_task2_compose"] = evaluate_split_dataset(
            model, k2_seqs, spec, device, args.seed + 2000, "KUPA Task 2 (Compose)", batch_size=args.batch_size
        )

    if args.stage1_ckpt is not None:
        print(f"[eval] Computing Stage 1 NLL baseline from {args.stage1_ckpt}...", file=sys.stderr, flush=True)
        s1_model = RhythmGPT1M(spec=spec, dropout=0.0).to(device)
        s1_ckpt = torch.load(args.stage1_ckpt, map_location=device, weights_only=False)
        s1_model.load_state_dict(s1_ckpt["model_state_dict"])
        s1_model.eval()
        tf_bs = min(256, max(1, int(args.batch_size)))
        for ds_key, ds_seqs in loaded_splits.items():
            if not ds_seqs or ds_key not in datasets_report:
                continue
            s1_tf = teacher_forcing_metrics(s1_model, ds_seqs, device, batch_size=tf_bs)
            sec = datasets_report[ds_key]
            s2_tf = sec["teacher_forcing_nll"]
            sec["stage1_teacher_forcing_nll"] = s1_tf
            delta: dict[str, float | None] = {}
            for m_key, s2_val in s2_tf.items():
                s1_val = s1_tf.get(m_key)
                delta[m_key] = (
                    round(float(s1_val - s2_val), 6)
                    if (s1_val is not None and s2_val is not None)
                    else None
                )
            sec["stage2_vs_stage1_nll_delta"] = delta

    steering_seqs = k2_seqs + k_seqs + (k1_seqs if not k2_seqs else [])
    report: dict[str, Any] = {"datasets": datasets_report}

    t1 = datasets_report.get("kupa_task1_copy", {})
    t2 = datasets_report.get("kupa_task2_compose", {})
    if t1.get("num_sequences", 0) > 0 and t2.get("num_sequences", 0) > 0:
        h1 = t1["human"].get("p_iki_gt_1s") or 0.0
        h2 = t2["human"].get("p_iki_gt_1s") or 0.0
        m1 = t1["rhythm_gpt_1m"].get("p_iki_gt_1s") or 0.0
        m2 = t2["rhythm_gpt_1m"].get("p_iki_gt_1s") or 0.0
        report["kupa_task2_vs_task1"] = {
            "human_gt_1s_ratio": round(h2 / h1, 4) if h1 > 0 else None,
            "model_gt_1s_ratio": round(m2 / m1, 4) if m1 > 0 else None,
        }

    report["speed_steering"] = evaluate_speed_steering(
        model, steering_seqs, spec, device, args.seed + 5000, batch_size=args.batch_size
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = format_markdown_report(report)
    (args.out_dir / "eval_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
