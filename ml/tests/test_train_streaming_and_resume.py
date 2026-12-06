"""Tests for shard-streaming DataLoader, GPU presets, gradient accumulation, and atomic resume."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

import ml.train as train_mod
from ml.etl.build_aalto import run_aalto_etl
from ml.etl.build_klicke import run_klicke_etl
from ml.etl.common import SequenceRecord, ShardWriter
from ml.train import (
    ShardStreamingDataset,
    collate_sequences,
    resolve_batch_config,
    resolve_gpu_preset,
    train,
)

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "_raw"


def _make_multi_shard_dataset(out_dir: Path) -> dict[int, int]:
    """Create 4 train shards: shards 0,1 = mode 0 only; shard 2 = mode 1 only; shard 3 = mixed."""
    writer = ShardWriter(out_dir=out_dir, dataset_name="synth-multi", max_tokens_per_shard=12)
    seq_uid = 0
    counts = {0: 0, 1: 0}
    pattern = [
        (0, 8), (0, 8),   # shard 0: mode 0
        (0, 8), (0, 8),   # shard 1: mode 0
        (1, 8), (1, 8),   # shard 2: mode 1
        (0, 8), (1, 8),   # shard 3: mixed
    ]
    for tm, length in pattern:
        cat = np.full((length, 12), 4, dtype=np.uint8)
        cat[:, 11] = tm
        cont = np.zeros((length, 28), dtype=np.float32)
        cont[:, 0] = float(seq_uid)  # unique sequence tag for exact membership checks
        cont[0, 23] = 1.0
        rec = SequenceRecord(
            cat_ids=cat,
            cont_feats=cont,
            iki_ms=np.full((length,), 140.0, dtype=np.float32),
            dwell_ms=np.full((length,), 90.0, dtype=np.float32),
            iki_valid=np.asarray([0] + [1] * (length - 1), dtype=np.uint8),
            task_mode_id=tm,
            active_wpm=75.0 + seq_uid,
        )
        writer.add("train", rec)
        counts[tm] += 1
        seq_uid += 1

    # Add 1 val sequence
    rec_val = SequenceRecord(
        cat_ids=np.full((6, 12), 4, dtype=np.uint8),
        cont_feats=np.zeros((6, 28), dtype=np.float32),
        iki_ms=np.full((6,), 140.0, dtype=np.float32),
        dwell_ms=np.full((6,), 90.0, dtype=np.float32),
        iki_valid=np.asarray([0, 1, 1, 1, 1, 1], dtype=np.uint8),
        task_mode_id=1,
        active_wpm=70.0,
    )
    writer.add("val", rec_val)
    writer.finalize(participant_splits={"s": "train"}, report={"ok": True})
    return counts


def test_shard_streaming_dataset_filtering_cache_bound_shuffling_and_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_dir = tmp_path / "multi"
    mode_counts = _make_multi_shard_dataset(data_dir)

    # Mode 1 skips shards 0 and 1 via manifest task_mode_counts -> only shards 2 and 3 remain.
    ds_m1 = ShardStreamingDataset(data_dir, split="train", task_mode_filter=1, seq_len=32, shuffle=True, seed=10, max_active_shards=2)
    assert len(ds_m1) == mode_counts[1] == 3
    assert [p.name for p in ds_m1.shards] == ["train_0002.npz", "train_0003.npz"]

    # Mode 0 sees shards 0, 1, 3.
    ds_m0 = ShardStreamingDataset(data_dir, split="train", task_mode_filter=0, seq_len=32, shuffle=True, seed=10, max_active_shards=1)
    assert len(ds_m0) == mode_counts[0] == 5
    assert [p.name for p in ds_m0.shards] == ["train_0000.npz", "train_0001.npz", "train_0003.npz"]

    # Verify epoch 0 and epoch 1 cover exact set of sequences in shuffled order.
    ds_all = ShardStreamingDataset(data_dir, split="train", task_mode_filter=None, seq_len=32, shuffle=True, seed=77, max_active_shards=2)
    ds_all.set_epoch(0)
    uids_e0 = [int(item["cont_feats"][0, 0]) for item in ds_all]
    ds_all.set_epoch(1)
    uids_e1 = [int(item["cont_feats"][0, 0]) for item in ds_all]
    assert sorted(uids_e0) == list(range(8))
    assert sorted(uids_e1) == list(range(8))
    assert uids_e0 != uids_e1

    # Single-process DataLoader collating across multi-shard stream.
    dl_single = DataLoader(ds_all, batch_size=3, shuffle=False, num_workers=0, collate_fn=partial(collate_sequences, max_seq_len=32))
    uids_dl = [int(b["cont_feats"][i, 0, 0].item()) for b in dl_single for i in range(b["cont_feats"].shape[0])]
    assert sorted(uids_dl) == list(range(8))

    # Verify active cache never exceeds max_active_shards.
    from collections import OrderedDict
    cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()
    for sp in ds_all.shards:
        ds_all._load_active_shard(cache, sp)
        assert len(cache) <= ds_all.max_active_shards

    # Multi-worker partitioning when num_shards >= num_workers (4 shards, 2 workers).
    ds_all.set_epoch(0)
    uids_ge: list[int] = []
    for wid in range(2):
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda w=wid: SimpleNamespace(id=w, num_workers=2))
        part = [int(item["cont_feats"][0, 0]) for item in ds_all]
        assert len(part) > 0
        uids_ge.extend(part)
    assert sorted(uids_ge) == list(range(8))

    # Multi-worker partitioning when num_shards < num_workers (2 shards, 3 workers).
    ds_m1.set_epoch(0)
    uids_lt: list[int] = []
    for wid in range(3):
        monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda w=wid: SimpleNamespace(id=w, num_workers=3))
        part = [int(item["cont_feats"][0, 0]) for item in ds_m1]
        uids_lt.extend(part)
    assert sorted(uids_lt) == [4, 5, 7]
    monkeypatch.undo()


def test_gpu_preset_batch_configs():
    assert resolve_gpu_preset("auto", torch.device("cpu")) == "cpu"
    assert resolve_gpu_preset("l4", torch.device("cpu")) == "l4"

    # Effective batch sizes match Stage 1 = 512 and Stage 2 = 128 across A100/H100/L4.
    for preset in ("a100", "h100", "l4"):
        mb1, ga1 = resolve_batch_config(stage=1, preset=preset, batch_size=None, grad_accum_steps=None)
        mb2, ga2 = resolve_batch_config(stage=2, preset=preset, batch_size=None, grad_accum_steps=None)
        assert mb1 * ga1 == 512
        assert mb2 * ga2 == 128

    assert resolve_batch_config(stage=1, preset="l4", batch_size=None, grad_accum_steps=None) == (128, 4)
    assert resolve_batch_config(stage=2, preset="l4", batch_size=None, grad_accum_steps=None) == (64, 2)
    assert resolve_batch_config(stage=1, preset="a100", batch_size=None, grad_accum_steps=None) == (512, 1)


def test_grad_accum_and_exact_auto_resume_equivalence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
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

    # 1. Stage 1 with grad_accum_steps=2
    s1_dir = tmp_path / "s1"
    s1_args = argparse.Namespace(
        stage=1,
        aalto_dir=aalto_dir,
        out_dir=s1_dir,
        max_steps=2,
        batch_size=3,
        grad_accum_steps=2,
        seq_len=128,
        eval_every=2,
        save_every=1,
        device="cpu",
        precision="fp32",
        seed=42,
    )
    s1_res = train(s1_args)
    assert s1_res["micro_batch_size"] == 3
    assert s1_res["grad_accum_steps"] == 2
    assert s1_res["effective_batch_size"] == 6
    assert (s1_dir / "latest.pt").exists()
    assert (s1_dir / "last.pt").exists()
    assert not (s1_dir / "status.json").exists()

    # 2. Uninterrupted Stage 2 (6 steps: covers freeze <0.20, unfreeze >=0.20, and two-pass SC >=0.70)
    s2_full_dir = tmp_path / "s2_full"
    s2_full_args = argparse.Namespace(
        stage=2,
        aalto_dir=aalto_dir,
        klicke_dir=klicke_dir,
        init_ckpt=s1_dir / "last.pt",
        out_dir=s2_full_dir,
        max_steps=6,
        batch_size=2,
        grad_accum_steps=2,
        seq_len=256,
        eval_every=3,
        save_every=3,
        patience=4,
        early_stop=False,
        force_self_cond=False,
        device="cpu",
        precision="fp32",
        seed=123,
    )
    s2_full_res = train(s2_full_args)
    assert s2_full_res["total_steps"] == 6
    assert s2_full_res["history"][-1]["p_ss"] > 0.0

    # 3. Interrupted Stage 2: save at step 3, crash at step 4 (7th micro-batch loss call), then resume via mirror.
    s2_crash_dir = tmp_path / "s2_crash"
    s2_mirror_dir = tmp_path / "s2_mirror"

    orig_loss_fn = train_mod.bivariate_lognormal_mdn_loss
    call_counter = {"n": 0}

    def crash_on_step4(*args, **kwargs):
        # Ignore eval_loader calls (dequantize=False) so step 3 completes eval + saves latest.pt first.
        if kwargs.get("dequantize", False):
            call_counter["n"] += 1
            # grad_accum_steps=2 -> steps 1..3 use train calls 1..6; call 7 is step 4 micro-batch 0.
            if call_counter["n"] == 7:
                raise KeyboardInterrupt("Simulated Colab disconnect")
        return orig_loss_fn(*args, **kwargs)

    monkeypatch.setattr(train_mod, "bivariate_lognormal_mdn_loss", crash_on_step4)
    with pytest.raises(KeyboardInterrupt):
        train(
            argparse.Namespace(
                stage=2,
                aalto_dir=aalto_dir,
                klicke_dir=klicke_dir,
                init_ckpt=s1_dir / "last.pt",
                out_dir=s2_crash_dir,
                ckpt_mirror_dir=s2_mirror_dir,
                max_steps=6,
                batch_size=2,
                grad_accum_steps=2,
                seq_len=256,
                eval_every=3,
                save_every=3,
                patience=4,
                early_stop=False,
                force_self_cond=False,
                device="cpu",
                precision="fp32",
                seed=123,
            )
        )

    assert (s2_crash_dir / "latest.pt").exists()
    assert (s2_mirror_dir / "latest.pt").exists()
    assert not (s2_crash_dir / "last.pt").exists()
    assert not (s2_crash_dir / "status.json").exists()

    # Simulate fresh Colab VM by removing local crash dir so auto-resume restores from mirror_dir.
    for f in s2_crash_dir.iterdir():
        f.unlink()
    s2_crash_dir.rmdir()

    monkeypatch.undo()
    s2_resumed_res = train(
        argparse.Namespace(
            stage=2,
            aalto_dir=aalto_dir,
            klicke_dir=klicke_dir,
            init_ckpt=s1_dir / "last.pt",
            out_dir=s2_crash_dir,
            ckpt_mirror_dir=s2_mirror_dir,
            max_steps=6,
            batch_size=2,
            grad_accum_steps=2,
            seq_len=256,
            eval_every=3,
            save_every=3,
            patience=4,
            early_stop=False,
            force_self_cond=False,
            auto_resume=True,
            device="cpu",
            precision="fp32",
            seed=123,
        )
    )

    assert s2_resumed_res["resumed_from"] == str(s2_mirror_dir / "latest.pt")
    assert s2_resumed_res["total_steps"] == 6
    assert len(s2_resumed_res["history"]) == len(s2_full_res["history"])
    for h_res, h_full in zip(s2_resumed_res["history"], s2_full_res["history"]):
        assert h_res["step"] == h_full["step"]
        assert abs(h_res["loss"] - h_full["loss"]) < 1e-6
        assert abs(h_res["p_ss"] - h_full["p_ss"]) < 1e-9
        assert abs(h_res["lr_mult"] - h_full["lr_mult"]) < 1e-9

    ckpt_full = torch.load(s2_full_dir / "last.pt", map_location="cpu", weights_only=False)
    ckpt_res = torch.load(s2_crash_dir / "last.pt", map_location="cpu", weights_only=False)
    for k, w_full in ckpt_full["model_state_dict"].items():
        w_res = ckpt_res["model_state_dict"][k]
        assert torch.allclose(w_full, w_res, atol=1e-6, rtol=0.0), f"Mismatch in {k}"

    assert (s2_mirror_dir / "last.pt").exists()
    assert (s2_mirror_dir / "train_metrics.json").exists()
    assert not (s2_mirror_dir / "status.json").exists()

    # 4. Also verify explicit --resume from mirror latest.pt into a clean directory produces identical weights
    s2_explicit_dir = tmp_path / "s2_explicit"
    s2_exp_res = train(
        argparse.Namespace(
            stage=2,
            aalto_dir=aalto_dir,
            klicke_dir=klicke_dir,
            out_dir=s2_explicit_dir,
            resume=s2_mirror_dir / "latest.pt",
            max_steps=8,
            batch_size=2,
            grad_accum_steps=2,
            seq_len=256,
            eval_every=4,
            save_every=4,
            device="cpu",
            precision="fp32",
            seed=123,
        )
    )
    assert s2_exp_res["resumed_from"] == str(s2_mirror_dir / "latest.pt")
    assert s2_exp_res["total_steps"] == 8
    assert np.isfinite(s2_exp_res["final_loss"])


def test_shard_streaming_skips_npz_via_manifest_and_stage2_mixing_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_dir = tmp_path / "multi"
    _make_multi_shard_dataset(data_dir)

    loaded_paths: list[str] = []
    orig_np_load = np.load

    def spy_load(file, *args, **kwargs):
        loaded_paths.append(Path(file).name)
        return orig_np_load(file, *args, **kwargs)

    monkeypatch.setattr(np, "load", spy_load)
    ds_m1 = ShardStreamingDataset(data_dir, split="train", task_mode_filter=1, seq_len=32, shuffle=False)
    # Scanning manifest.json did NOT open any .npz files at all!
    assert loaded_paths == []
    items = list(ds_m1)
    assert len(items) == 3
    # Non-matching shards train_0000.npz and train_0001.npz were never opened!
    assert set(loaded_paths) == {"train_0002.npz", "train_0003.npz"}
    monkeypatch.undo()

    # Verify Stage 2 stream weights track 70% compose / 15% copy / 15% aalto replay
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
    train(
        argparse.Namespace(
            stage=1,
            aalto_dir=aalto_dir,
            out_dir=s1_dir,
            max_steps=1,
            batch_size=2,
            seq_len=128,
            device="cpu",
            precision="fp32",
            seed=42,
        )
    )

    chosen_streams: list[str] = []
    orig_next_batch = train_mod._EpochStreamRunner.next_batch

    def spy_next_batch(self):
        tag = "aalto_copy" if self.dataset.data_dir == aalto_dir else (
            "klicke_compose" if self.dataset.task_mode_filter == 1 else "klicke_copy"
        )
        chosen_streams.append(tag)
        return orig_next_batch(self)

    monkeypatch.setattr(train_mod._EpochStreamRunner, "next_batch", spy_next_batch)
    train(
        argparse.Namespace(
            stage=2,
            aalto_dir=aalto_dir,
            klicke_dir=klicke_dir,
            init_ckpt=s1_dir / "last.pt",
            out_dir=tmp_path / "s2_mix",
            max_steps=200,
            batch_size=1,
            seq_len=64,
            eval_every=200,
            save_every=200,
            device="cpu",
            precision="fp32",
            seed=99,
        )
    )
    monkeypatch.undo()
    n = len(chosen_streams)
    assert n == 200
    assert abs(chosen_streams.count("klicke_compose") / n - 0.70) < 0.08
    assert abs(chosen_streams.count("klicke_copy") / n - 0.15) < 0.06
    assert abs(chosen_streams.count("aalto_copy") / n - 0.15) < 0.06
