"""Export RhythmGPT-1M single-step static sliding-window KV-cache graph to ONNX Opset 17 FP32."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from ml.features import load_model_spec
from ml.model import RhythmGPT1M


def export_onnx_model(
    ckpt_path: Path | None,
    out_path: Path,
    verify_steps: int = 256,
    spec_path: Path | None = None,
    simplify: bool = True,
) -> dict[str, Any]:
    spec = load_model_spec(spec_path)
    model = RhythmGPT1M(spec=spec, dropout=0.0).eval()
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    w = model.infer_window
    n_layers = model.n_layers
    n_heads = model.n_heads
    head_dim = model.head_dim

    dummy_cat = torch.zeros((1, 12), dtype=torch.int64)
    dummy_cat[0, 0] = 4
    dummy_cat[0, 1] = 1
    dummy_cat[0, 2] = 2
    dummy_cont = torch.zeros((1, 28), dtype=torch.float32)
    dummy_past_k = torch.zeros((n_layers, 1, n_heads, w, head_dim), dtype=torch.float32)
    dummy_past_v = torch.zeros((n_layers, 1, n_heads, w, head_dim), dtype=torch.float32)
    dummy_mask = torch.full((1, 1, 1, w + 1), -1e4, dtype=torch.float32)
    dummy_mask[0, 0, 0, w] = 0.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_cat, dummy_cont, dummy_past_k, dummy_past_v, dummy_mask),
            str(out_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["cat_ids", "cont_feats", "past_k", "past_v", "attn_mask"],
            output_names=["mdn_params", "present_k", "present_v"],
            dynamo=False,
        )

    simplified = False
    if simplify:
        try:
            import onnxsim  # type: ignore

            loaded_model = onnx.load(str(out_path))
            sim_model, ok = onnxsim.simplify(loaded_model)
            if ok:
                onnx.save(sim_model, str(out_path))
                simplified = True
        except Exception:
            simplified = False

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    file_size_bytes = out_path.stat().st_size
    parity = verify_onnx_numerical_parity(model, out_path, num_steps=verify_steps)

    report = {
        "onnx_path": str(out_path),
        "opset_version": 17,
        "simplified_with_onnxsim": simplified,
        "file_size_bytes": file_size_bytes,
        "file_size_mib": round(file_size_bytes / (1024.0 * 1024.0), 4),
        "param_count": model.count_parameters(),
        **parity,
    }
    return report


def verify_onnx_numerical_parity(
    model: RhythmGPT1M,
    onnx_path: Path,
    num_steps: int = 256,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compare PyTorch parallel window_size=128 forward vs ONNX sequential step rollout."""
    rng = np.random.default_rng(seed)
    cat_seq = np.zeros((1, num_steps, 12), dtype=np.int64)
    cat_seq[0, :, 0:3] = rng.integers(4, 54, size=(num_steps, 3))
    cat_seq[0, :, 3:6] = rng.integers(1, 4, size=(num_steps, 3))
    cat_seq[0, :, 6:9] = rng.integers(1, 10, size=(num_steps, 3))
    cat_seq[0, :, 9] = rng.integers(1, 9, size=(num_steps,))
    cat_seq[0, :, 10] = rng.integers(0, 8, size=(num_steps,))
    cat_seq[0, :, 11] = rng.integers(0, 2, size=(num_steps,))
    cont_seq = rng.normal(0.0, 0.5, size=(1, num_steps, 28)).astype(np.float32)

    model.eval()
    with torch.no_grad():
        mdn_pt = (
            model.forward_train(
                torch.from_numpy(cat_seq),
                torch.from_numpy(cont_seq),
                window_size=model.infer_window,
            )
            .squeeze(0)
            .cpu()
            .numpy()
        )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    w = model.infer_window
    past_k = np.zeros((model.n_layers, 1, model.n_heads, w, model.head_dim), dtype=np.float32)
    past_v = np.zeros((model.n_layers, 1, model.n_heads, w, model.head_dim), dtype=np.float32)
    attn_mask = np.full((1, 1, 1, w + 1), -1e4, dtype=np.float32)
    attn_mask[0, 0, 0, w] = 0.0

    mdn_onnx = np.zeros((num_steps, 48), dtype=np.float32)
    step_times_ms: list[float] = []

    for t in range(num_steps):
        t0 = time.perf_counter()
        out_mdn, present_k, present_v = sess.run(
            ["mdn_params", "present_k", "present_v"],
            {
                "cat_ids": cat_seq[:, t, :],
                "cont_feats": cont_seq[:, t, :],
                "past_k": past_k,
                "past_v": past_v,
                "attn_mask": attn_mask,
            },
        )
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        mdn_onnx[t] = out_mdn[0]
        past_k = present_k
        past_v = present_v
        if t < w:
            attn_mask[0, 0, 0, (w - 1) - t] = 0.0

    diff_all = np.abs(mdn_pt - mdn_onnx)
    max_abs_diff = float(np.max(diff_all))
    tail_start = min(num_steps - 1, model.infer_window)
    max_abs_diff_tail = float(np.max(diff_all[tail_start:]))

    if max_abs_diff >= 1e-4:
        raise AssertionError(
            f"ONNX numerical parity failed: max_abs_diff={max_abs_diff:.6e} >= 1e-4"
        )

    return {
        "verify_steps": num_steps,
        "max_abs_diff_all": max_abs_diff,
        "max_abs_diff_tail_128_plus": max_abs_diff_tail,
        "cpu_step_latency_ms_mean": round(float(np.mean(step_times_ms)), 4),
        "cpu_step_latency_ms_p50": round(float(np.percentile(step_times_ms, 50)), 4),
        "cpu_step_latency_ms_p95": round(float(np.percentile(step_times_ms, 95)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RhythmGPT-1M to static Opset 17 FP32 ONNX")
    parser.add_argument("--ckpt", type=Path, default=None, help="Checkpoint .pt (omit only for untrained test)")
    parser.add_argument("--out", type=Path, required=True, help="Output .onnx path")
    parser.add_argument("--verify-steps", type=int, default=256)
    parser.add_argument("--no-simplify", action="store_true")
    parser.add_argument("--spec", type=Path, default=None)
    args = parser.parse_args()

    report = export_onnx_model(
        ckpt_path=args.ckpt,
        out_path=args.out,
        verify_steps=args.verify_steps,
        spec_path=args.spec,
        simplify=not args.no_simplify,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
