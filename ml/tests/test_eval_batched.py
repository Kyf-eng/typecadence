"""Parity and end-to-end unit tests for GPU-batched evaluation optimizations."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.etl.build_klicke import run_klicke_etl
from ml.etl.build_kupa import run_kupa_etl
from ml.eval_benchmark import (
    ROOT,
    run_heuristic_node,
    teacher_forcing_metrics,
)
from ml.features import extract_features, load_model_spec, reconstruct_steps_from_tensors
from ml.model import RhythmGPT1M
from ml.sampler import (
    Mulberry32,
    _mulberry32_next_batch,
    _sample_truncated_standard_normal,
    _sample_truncated_standard_normal_batch,
    rollout_sequence_pytorch,
    rollout_sequences_batched_pytorch,
)

RAW_DIR = ROOT / "data" / "_raw"


def _make_synthetic_sequence(
    length: int,
    seed: int,
    task_mode: int,
    active_wpm: float,
    spec,
) -> dict:
    rng = np.random.default_rng(seed)
    cat = np.zeros((length, 12), dtype=np.int64)
    if length > 0:
        cat[:, 0:3] = rng.integers(4, 54, size=(length, 3))
        cat[:, 3:6] = rng.integers(1, 4, size=(length, 3))
        cat[:, 6:9] = rng.integers(1, 10, size=(length, 3))
        cat[:, 9] = rng.integers(1, 9, size=(length,))
        cat[:, 10] = rng.integers(0, 8, size=(length,))
        cat[:, 11] = task_mode

    bs_id = spec.key_to_id["Backspace"]
    if length >= 5:
        cat[2, 0] = bs_id
        cat[2, 10] = 0
        cat[3, 0] = bs_id
        cat[3, 10] = 0
        cat[4, 0] = bs_id
        cat[4, 10] = 0
        cat[min(length - 1, 6), 10] = 3
        cat[min(length - 1, 7), 10] = 7

    cont = rng.normal(0.0, 0.3, size=(length, 28)).astype(np.float32)
    if length > 0:
        cont[:, 11] = (rng.random(length) < 0.25).astype(np.float32)
        cont[:, 21] = 0.0
        if length >= 3:
            cont[2, 21] = 1.0
        cont[:, 23] = 0.0
        cont[0, 23] = 1.0

    iki = rng.uniform(55.0, 420.0, size=(length,)).astype(np.float32)
    dwell = rng.uniform(45.0, 150.0, size=(length,)).astype(np.float32)
    iki_valid = np.ones((length,), dtype=np.uint8)
    if length > 0:
        iki_valid[0] = 0

    return {
        "cat_ids": cat,
        "cont_feats": cont,
        "iki_ms": iki,
        "dwell_ms": dwell,
        "iki_valid": iki_valid,
        "task_mode": task_mode,
        "active_wpm": active_wpm,
    }


def test_mulberry32_and_trunc_normal_batch_bit_exact():
    seeds = [
        0,
        1,
        7,
        42,
        99,
        1234,
        65535,
        0x7FFFFFFF,
        0x80000000,
        0xFFFFFFFF,
        (1 << 35) + 12345,
        (1 << 40) - 1,
        987654321,
        314159265,
        271828182,
        4294967295,
    ]
    assert len(seeds) == 16

    state = np.array([s & 0xFFFFFFFF for s in seeds], dtype=np.uint32)
    scalars = [Mulberry32(s) for s in seeds]

    for _ in range(100):
        state, batch_vals = _mulberry32_next_batch(state)
        scalar_vals = [rng.random() for rng in scalars]
        for idx, (bv, sv) in enumerate(zip(batch_vals.tolist(), scalar_vals)):
            assert bv == sv, f"Mulberry32 mismatch at seed idx={idx}: {bv} != {sv}"

    state_norm = np.array([s & 0xFFFFFFFF for s in seeds], dtype=np.uint32)
    scalars_norm = [Mulberry32(s) for s in seeds]
    for _ in range(40):
        z_batch = _sample_truncated_standard_normal_batch(state_norm, 2.2)
        z_scalar = [_sample_truncated_standard_normal(rng, 2.2) for rng in scalars_norm]
        np.testing.assert_allclose(z_batch, z_scalar, rtol=0.0, atol=1e-15)
        for idx, rng in enumerate(scalars_norm):
            assert int(state_norm[idx]) == rng.state


def test_rollout_sequences_batched_parity_and_overrides():
    spec = load_model_spec()
    torch.manual_seed(11)
    model = RhythmGPT1M(spec=spec, dropout=0.0).eval()

    lengths = [24, 7, 135, 1, 19]
    modes = [0, 1, 1, 0, 1]
    wpms = [42.5, 68.0, 95.0, 55.0, 110.0]
    seqs = [
        _make_synthetic_sequence(L, seed=100 + i, task_mode=modes[i], active_wpm=wpms[i], spec=spec)
        for i, L in enumerate(lengths)
    ]
    cat_orig = [s["cat_ids"].copy() for s in seqs]
    cont_orig = [s["cont_feats"].copy() for s in seqs]
    seeds = [500 + i * 17 for i in range(len(seqs))]

    batched_bs1 = rollout_sequences_batched_pytorch(
        model,
        seqs,
        seeds=seeds,
        spec=spec,
        device="cpu",
        batch_size=1,
        enforce_constraints=True,
    )
    batched = rollout_sequences_batched_pytorch(
        model,
        seqs,
        seeds=seeds,
        spec=spec,
        device="cpu",
        batch_size=2,
        enforce_constraints=True,
    )
    assert len(batched_bs1) == len(seqs)
    assert len(batched) == len(seqs)

    # Caller's input buffers must never be mutated.
    for i, s in enumerate(seqs):
        assert np.array_equal(s["cat_ids"], cat_orig[i])
        assert np.array_equal(s["cont_feats"], cont_orig[i])

    for i, s in enumerate(seqs):
        ref = rollout_sequence_pytorch(
            model,
            cat_ids=s["cat_ids"],
            cont_static=s["cont_feats"],
            target_wpm=float(s["active_wpm"]),
            task_mode=spec.raw["task_mode_vocab"][int(s["task_mode"])],
            seed=seeds[i],
            spec=spec,
            device="cpu",
            enforce_constraints=True,
        )
        bs1_diff_i = np.max(np.abs(np.asarray(batched_bs1[i]["raw_iki_ms"]) - np.asarray(ref["raw_iki_ms"])))
        bs1_diff_d = np.max(np.abs(np.asarray(batched_bs1[i]["raw_dwell_ms"]) - np.asarray(ref["raw_dwell_ms"])))
        assert bs1_diff_i == 0.0, f"seq {i} bs=1 raw_iki diff={bs1_diff_i}"
        assert bs1_diff_d == 0.0, f"seq {i} bs=1 raw_dwell diff={bs1_diff_d}"

        ref_iki = np.asarray(ref["raw_iki_ms"])
        ref_dwell = np.asarray(ref["raw_dwell_ms"])
        rel_diff_i = np.max(np.abs(np.asarray(batched[i]["raw_iki_ms"]) - ref_iki) / np.maximum(1e-9, ref_iki))
        rel_diff_d = np.max(np.abs(np.asarray(batched[i]["raw_dwell_ms"]) - ref_dwell) / np.maximum(1e-9, ref_dwell))
        assert rel_diff_i < 1e-5, f"seq {i} raw_iki rel diff={rel_diff_i}"
        assert rel_diff_d < 1e-5, f"seq {i} raw_dwell rel diff={rel_diff_d}"
        assert batched[i]["iki_ms"] == ref["iki_ms"]
        assert batched[i]["dwell_ms"] == ref["dwell_ms"]

    # Override parameters + enforce_constraints=False + length=0 edge case.
    seq_with_empty = [_make_synthetic_sequence(0, seed=999, task_mode=0, active_wpm=60.0, spec=spec), *seqs[:2]]
    override_res = rollout_sequences_batched_pytorch(
        model,
        seq_with_empty,
        seeds=[1, 2, 3],
        spec=spec,
        device="cpu",
        batch_size=2,
        enforce_constraints=False,
        target_wpm_override=90.0,
        task_mode_override="compose",
    )
    assert override_res[0] == {"raw_iki_ms": [], "raw_dwell_ms": [], "iki_ms": [], "dwell_ms": []}
    for j in (1, 2):
        ref_ov = rollout_sequence_pytorch(
            model,
            cat_ids=seq_with_empty[j]["cat_ids"],
            cont_static=seq_with_empty[j]["cont_feats"],
            target_wpm=90.0,
            task_mode="compose",
            seed=[1, 2, 3][j],
            spec=spec,
            device="cpu",
            enforce_constraints=False,
        )
        ref_ov_i = np.asarray(ref_ov["raw_iki_ms"])
        ref_ov_d = np.asarray(ref_ov["raw_dwell_ms"])
        assert np.max(np.abs(np.asarray(override_res[j]["raw_iki_ms"]) - ref_ov_i) / np.maximum(1e-9, ref_ov_i)) < 1e-5
        assert np.max(np.abs(np.asarray(override_res[j]["raw_dwell_ms"]) - ref_ov_d) / np.maximum(1e-9, ref_ov_d)) < 1e-5
        assert override_res[j]["iki_ms"] == ref_ov["iki_ms"]
        assert override_res[j]["dwell_ms"] == ref_ov["dwell_ms"]


def test_teacher_forcing_metrics_batched_no_padding_leak():
    spec = load_model_spec()
    torch.manual_seed(29)
    model = RhythmGPT1M(spec=spec, dropout=0.0).eval()

    seqs = [
        _make_synthetic_sequence(32, seed=10, task_mode=1, active_wpm=70.0, spec=spec),
        _make_synthetic_sequence(6, seed=11, task_mode=0, active_wpm=85.0, spec=spec),
        _make_synthetic_sequence(14, seed=12, task_mode=1, active_wpm=50.0, spec=spec),
        _make_synthetic_sequence(2, seed=13, task_mode=0, active_wpm=65.0, spec=spec),
    ]
    tf_single = teacher_forcing_metrics(model, seqs, torch.device("cpu"), batch_size=1)
    tf_batched = teacher_forcing_metrics(model, seqs, torch.device("cpu"), batch_size=2)

    assert tf_single["bs_nll"] is not None
    assert tf_single["sent_start_nll"] is not None
    assert tf_single["word_mid_nll"] is not None

    for key, val_s in tf_single.items():
        val_b = tf_batched[key]
        if val_s is None:
            assert val_b is None
        else:
            assert val_b is not None
            assert abs(val_b - val_s) < 1e-5, f"TF mismatch for {key}: {val_b} vs {val_s}"


def _steps_from_text_sequence(text: str, spec, with_backspaces: bool = False) -> tuple[np.ndarray, np.ndarray]:
    steps: list[dict] = []
    cur = ""
    for ch in text:
        before = cur
        if ch == "\n":
            cur += "\n"
            steps.append({"kind": "enter", "ikiMs": 220, "dwellMs": 55, "before": before, "after": cur})
        else:
            cur += ch
            steps.append({"kind": "character", "character": ch, "ikiMs": 150, "dwellMs": 55, "before": before, "after": cur})
    if with_backspaces:
        for idx in range(3):
            before = cur
            if cur and not cur.endswith("\n"):
                cur = cur[:-1]
            st = {"kind": "backspace", "ikiMs": 180, "dwellMs": 50, "before": before, "after": cur}
            if idx == 0:
                st["pauseHint"] = "cognitive"
            steps.append(st)
        before = cur
        cur += "z"
        steps.append({"kind": "character", "character": "z", "ikiMs": 200, "dwellMs": 55, "before": before, "after": cur})
    return extract_features(steps, spec=spec, task_mode="compose", target_wpm=68.0)


def test_run_heuristic_node_compact_before_and_chunking():
    spec = load_model_spec()
    texts = [
        ("Hello world!  How?\nNew para.\n  Leading", True),
        ("A", False),
        ("Word1, word2; Yes.\nSecond line!  Done", True),
        ("   Spaces first. Next sentence?", False),
    ]
    seqs = []
    for i, (txt, with_bs) in enumerate(texts):
        cat, cont = _steps_from_text_sequence(txt, spec, with_backspaces=with_bs)
        seqs.append({
            "cat_ids": cat,
            "cont_feats": cont,
            "active_wpm": 55.0 + i * 10.0,
        })

    ikis_fast, dwells_fast = run_heuristic_node(seqs, spec, seed=777, chunk_size=2)

    bundle_script = ROOT / "scripts" / "eval-heuristic.bundle.mjs"
    eval_script = bundle_script if bundle_script.exists() else (ROOT / "scripts" / "eval-heuristic.mjs")
    payload = {
        "sequences": [
            {
                "steps": reconstruct_steps_from_tensors(s["cat_ids"], s["cont_feats"], spec, compact_before=False),
                "target_wpm": float(s["active_wpm"]),
                "seed": 777 + i,
            }
            for i, s in enumerate(seqs)
        ]
    }
    proc = subprocess.run(
        ["node", str(eval_script)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    ref = json.loads(proc.stdout)["results"]
    assert len(ikis_fast) == len(ref)
    for i, item in enumerate(ref):
        assert np.array_equal(ikis_fast[i], np.asarray(item["iki_ms"], dtype=np.float32))
        assert np.array_equal(dwells_fast[i], np.asarray(item["dwell_ms"], dtype=np.float32))


def test_eval_benchmark_e2e_with_stage1_ckpt(tmp_path: Path):
    spec = load_model_spec()
    klicke_dir = tmp_path / "klicke"
    kupa_dir = tmp_path / "kupa"

    run_klicke_etl(
        [("10010800", RAW_DIR / "klicke-writing.csv")],
        [("10010800", RAW_DIR / "klicke-copy-transcription.csv")],
        klicke_dir,
        seq_len=64,
        stride=64,
        smoke_split=True,
    )
    run_kupa_etl(
        [RAW_DIR / "kupa-task1-prefix.csv"],
        [RAW_DIR / "kupa-task2-prefix.csv"],
        kupa_dir,
        max_len=64,
        stride=64,
    )

    torch.manual_seed(1)
    s1 = RhythmGPT1M(spec=spec, dropout=0.0)
    s1_ckpt = tmp_path / "stage1.pt"
    torch.save({"model_state_dict": s1.state_dict()}, s1_ckpt)

    torch.manual_seed(2)
    s2 = RhythmGPT1M(spec=spec, dropout=0.0)
    s2_ckpt = tmp_path / "stage2.pt"
    torch.save({"model_state_dict": s2.state_dict()}, s2_ckpt)

    out_dir = tmp_path / "eval_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.eval_benchmark",
            "--ckpt",
            str(s2_ckpt),
            "--stage1-ckpt",
            str(s1_ckpt),
            "--klicke-dir",
            str(klicke_dir),
            "--kupa-dir",
            str(kupa_dir),
            "--out-dir",
            str(out_dir),
            "--device",
            "cpu",
            "--batch-size",
            "4",
            "--max-seqs",
            "4",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Stage 2 vs Stage 1" in proc.stdout

    rep_json = json.loads((out_dir / "eval_report.json").read_text(encoding="utf-8"))
    rep_md = (out_dir / "eval_report.md").read_text(encoding="utf-8")
    assert "Stage 2 vs Stage 1" in rep_md

    for ds_key in ("klicke_test", "kupa_task1_copy", "kupa_task2_compose"):
        sec = rep_json["datasets"][ds_key]
        assert sec["num_sequences"] > 0
        assert "stage1_teacher_forcing_nll" in sec
        assert "stage2_vs_stage1_nll_delta" in sec
        expected_delta = round(sec["stage1_teacher_forcing_nll"]["nll"] - sec["teacher_forcing_nll"]["nll"], 6)
        assert sec["stage2_vs_stage1_nll_delta"]["nll"] == expected_delta

    assert "kupa_task2_vs_task1" in rep_json
    assert len(rep_json["speed_steering"]["measured_active_wpm"]) == 5
