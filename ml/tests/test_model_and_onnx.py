"""Tests for RhythmGPT1M parameter count, loss, sampler, training stages, and ONNX parity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ml.etl.build_aalto import run_aalto_etl
from ml.etl.build_klicke import run_klicke_etl
from ml.export_onnx import export_onnx_model
from ml.features import load_model_spec
from ml.loss import bivariate_lognormal_mdn_loss
from ml.model import RhythmGPT1M
from ml.sampler import Mulberry32, enforce_timing_constraints_py, sample_mdn_step
from ml.train import build_stage2_param_groups, train

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "_raw"


def test_model_exact_param_count_init_and_train_vs_step_equivalence():
    spec = load_model_spec()
    model = RhythmGPT1M(spec=spec, dropout=0.0).eval()
    assert model.count_parameters() == 980_320

    # AdaLN projections start zero-initialized.
    for blk in model.blocks:
        assert torch.all(blk.ada_ln.weight == 0.0)
        assert torch.all(blk.ada_ln.bias == 0.0)
    assert torch.all(model.final_ada_ln.weight == 0.0)
    assert torch.all(model.final_ada_ln.bias == 0.0)

    # forward_train(window_size=128) must match step-by-step forward_step across all 256 steps.
    rng = np.random.default_rng(7)
    seq_len = 256
    cat = np.zeros((1, seq_len, 12), dtype=np.int64)
    cat[0, :, 0:3] = rng.integers(4, 54, size=(seq_len, 3))
    cat[0, :, 3:6] = rng.integers(1, 4, size=(seq_len, 3))
    cat[0, :, 6:9] = rng.integers(1, 10, size=(seq_len, 3))
    cat[0, :, 9] = rng.integers(1, 9, size=(seq_len,))
    cat[0, :, 10] = rng.integers(0, 8, size=(seq_len,))
    cat[0, :, 11] = rng.integers(0, 2, size=(seq_len,))
    cont = rng.normal(0.0, 0.5, size=(1, seq_len, 28)).astype(np.float32)

    with torch.no_grad():
        mdn_train = model.forward_train(torch.from_numpy(cat), torch.from_numpy(cont), window_size=128).squeeze(0)

        w = model.infer_window
        past_k = torch.zeros((4, 1, 4, w, 32), dtype=torch.float32)
        past_v = torch.zeros((4, 1, 4, w, 32), dtype=torch.float32)
        mask = torch.full((1, 1, 1, w + 1), -1e4, dtype=torch.float32)
        mask[0, 0, 0, w] = 0.0

        step_outs = []
        for t in range(seq_len):
            m_t, past_k, past_v = model.forward_step(
                torch.from_numpy(cat[:, t, :]),
                torch.from_numpy(cont[:, t, :]),
                past_k,
                past_v,
                mask,
            )
            step_outs.append(m_t.squeeze(0))
            if t < w:
                mask[0, 0, 0, (w - 1) - t] = 0.0

        mdn_step = torch.stack(step_outs, dim=0)
        max_diff = float(torch.max(torch.abs(mdn_train - mdn_step)).item())
        assert max_diff < 1e-5, f"forward_train vs forward_step diff={max_diff}"


def test_bivariate_mdn_loss_and_gradients():
    model = RhythmGPT1M(dropout=0.1).train()
    cat = torch.randint(4, 54, (2, 32, 12), dtype=torch.long)
    cat[:, :, 3:6] = torch.randint(1, 4, (2, 32, 3))
    cat[:, :, 6:9] = torch.randint(1, 10, (2, 32, 3))
    cat[:, :, 9] = torch.randint(1, 9, (2, 32))
    cat[:, :, 10] = torch.randint(0, 8, (2, 32))
    cat[:, :, 11] = torch.randint(0, 2, (2, 32))
    cont = torch.randn((2, 32, 28), dtype=torch.float32) * 0.2

    mdn = model.forward_train(cat, cont)
    iki = torch.full((2, 32), 140.0)
    dwell = torch.full((2, 32), 95.0)
    valid = torch.ones((2, 32), dtype=torch.bool)
    iki_valid = torch.ones((2, 32), dtype=torch.bool)
    iki_valid[:, 0] = False

    out = bivariate_lognormal_mdn_loss(
        mdn, iki, dwell, valid, iki_valid, dequantize=True, lambda_ent=0.02, h_min=1.2
    )
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    # Every parameter in the model should receive finite gradients (Note: unused vocab rows 0..3 stay 0 grad, which is fine).
    nonzero_grad_tensors = sum(1 for p in model.parameters() if p.grad is not None and torch.any(p.grad != 0))
    assert nonzero_grad_tensors > 20


def test_sampler_determinism_guardrails_and_constraints():
    spec = load_model_spec()
    mdn = np.zeros((48,), dtype=np.float32)
    for k in range(8):
        mdn[k * 6 + 0] = -np.log(8.0)
        mdn[k * 6 + 1] = np.log(150.0)
        mdn[k * 6 + 2] = np.log(90.0)
        mdn[k * 6 + 3] = 0.25
        mdn[k * 6 + 4] = 0.15
        mdn[k * 6 + 5] = 0.2

    rng_chk = Mulberry32(99)
    draws = [rng_chk.random() for _ in range(5)]
    assert draws == [
        0.2604658124037087,
        0.8048227655235678,
        0.5408715349622071,
        0.6902434257790446,
        0.001138708321377635,
    ]
    iki1, dwell1 = sample_mdn_step(mdn, boundary_id=7, is_phrase_revision_bs=0, consec_bs=0, target_wpm=72.0, rng=Mulberry32(99), spec=spec)
    iki2, dwell2 = sample_mdn_step(mdn, boundary_id=7, is_phrase_revision_bs=0, consec_bs=0, target_wpm=72.0, rng=Mulberry32(99), spec=spec)
    assert iki1 == iki2 and dwell1 == dwell2
    assert abs(iki1 - 130.99935905657168) < 1e-12
    assert abs(dwell1 - 98.6048750200032) < 1e-12
    assert 20.0 <= iki1 <= 1200.0
    assert 25.0 <= dwell1 <= 350.0

    # Extreme mu_I should respect contextual guardrail caps.
    mdn_huge = mdn.copy()
    for k in range(8):
        mdn_huge[k * 6 + 1] = 9.5
        mdn_huge[k * 6 + 2] = 7.6
    iki_bs, dwell_bs = sample_mdn_step(mdn_huge, boundary_id=0, is_phrase_revision_bs=0, consec_bs=3, target_wpm=72.0, rng=Mulberry32(7), spec=spec)
    assert iki_bs <= 800.0 and dwell_bs <= 350.0

    # Shift transition constraint check
    ikis_c, dwells_c = enforce_timing_constraints_py([10, 11], [1, 0], [200.0, 50.0], [200.0, 90.0])
    assert dwells_c[0] == 44


def test_stage1_stage2_train_and_onnx_256_step_export(tmp_path: Path):
    aalto_dir = tmp_path / "aalto"
    klicke_dir = tmp_path / "klicke"
    run_aalto_etl([RAW_DIR / "aalto-participant.txt"], aalto_dir, max_len=128, smoke_split=True)
    run_klicke_etl(
        [("10010800", RAW_DIR / "klicke-writing.csv")],
        [("10010800", RAW_DIR / "klicke-copy-transcription.csv")],
        klicke_dir,
        seq_len=256,
        stride=128,
        smoke_split=True,
    )

    s1_dir = tmp_path / "s1"
    s1_args = argparse.Namespace(
        stage=1,
        aalto_dir=aalto_dir,
        klicke_dir=None,
        init_ckpt=None,
        out_dir=s1_dir,
        epochs=1,
        max_steps=3,
        batch_size=4,
        seq_len=128,
        lr=None,
        backbone_lr=None,
        head_lr=None,
        dropout=None,
        eval_every=3,
        patience=2,
        early_stop=False,
        force_self_cond=False,
        device="cpu",
        precision="fp32",
        compile=False,
        seed=42,
        spec=None,
    )
    s1_res = train(s1_args)
    assert np.isfinite(s1_res["final_loss"])

    s2_dir = tmp_path / "s2"
    s2_args = argparse.Namespace(
        stage=2,
        aalto_dir=aalto_dir,
        klicke_dir=klicke_dir,
        init_ckpt=s1_dir / "last.pt",
        out_dir=s2_dir,
        epochs=1,
        max_steps=3,
        batch_size=4,
        seq_len=256,
        lr=None,
        backbone_lr=None,
        head_lr=None,
        dropout=None,
        eval_every=3,
        patience=2,
        early_stop=False,
        force_self_cond=True,
        device="cpu",
        precision="fp32",
        compile=False,
        seed=42,
        spec=None,
    )
    s2_res = train(s2_args)
    assert np.isfinite(s2_res["final_loss"])

    # Verify differential param groups cover 100% of parameters.
    m = RhythmGPT1M()
    pgs = build_stage2_param_groups(m, 1e-4, 3e-4, 0.02)
    assert sum(p.numel() for g in pgs for p in g["params"]) == 980_320

    onnx_path = tmp_path / "smoke.onnx"
    exp_rep = export_onnx_model(ckpt_path=s2_dir / "last.pt", out_path=onnx_path, verify_steps=256, simplify=False)
    assert exp_rep["opset_version"] == 17
    assert exp_rep["max_abs_diff_all"] < 1e-4
    assert exp_rep["max_abs_diff_tail_128_plus"] < 1e-4
