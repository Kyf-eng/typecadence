"""Unit and real-raw-excerpt tests for ETL pipelines."""

from __future__ import annotations

import csv
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from ml.etl.build_aalto import (
    load_allowed_aalto_participants_from_stream,
    parse_aalto_file,
    run_aalto_etl,
)
from ml.etl.build_klicke import parse_klicke_file, run_klicke_etl
from ml.etl.build_kupa import parse_kupa_file, run_kupa_etl
from ml.etl.common import (
    CleanedStep,
    RawKeyEvent,
    SequenceRecord,
    ShardWriter,
    StatsAccumulator,
    assign_author_split,
    clean_and_segment_events,
    compute_active_wpm,
)
from ml.features import load_model_spec

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "_raw"


def test_aalto_modifier_stripping_and_space_to_n_iki():
    spec = load_model_spec()
    parsed, counts = parse_aalto_file(RAW_DIR / "aalto-participant.txt", spec)
    assert "100001" in parsed
    assert counts["stripped_modifiers"] > 0

    # Verify Space -> N in first section matches Spec 0.2: 2855 - 2671 = 184ms (not 56ms after SHIFT).
    # In absolute timestamps of section 1090979: Space at row 27 press=1473275375183, SHIFT at row 28 press=1473275375311,
    # N at row 29 press=1473275375367 -> 1473275375367 - 1473275375183 = 184ms!
    first_sec = parsed["100001"][0]
    segs, _ = clean_and_segment_events(first_sec)
    seg0 = segs[0]
    for idx in range(1, len(seg0)):
        if seg0[idx - 1].key_code == "Space" and seg0[idx].key_code == "KeyN" and seg0[idx].character == "N":
            assert seg0[idx].iki_ms == 184.0
            break
    else:
        raise AssertionError("Space -> N transition not found in Aalto first section")


def test_kupa_physical_pairing_and_backspace_repeat_reconstruction(tmp_path: Path):
    spec = load_model_spec()
    # Synthetic KUPA log with Shift released before KeyI ('I' down -> 'i' up) + Backspace repeat + Ctrl+C cut.
    csv_path = tmp_path / "kupa_synth.csv"
    rows = [
        ["id", "time", "type", "key", "key_code", "alt_key", "ctrl_key", "meta_key", "shift_key", "is_repeat", "range_start", "range_end", "text"],
        ["p1", "1000", "down", "Shift", "ShiftLeft", "", "", "", "True", "", "0.0", "0.0", ""],
        ["p1", "1100", "down", "I", "KeyI", "", "", "", "True", "", "0.0", "0.0", ""],
        ["p1", "1180", "up", "Shift", "ShiftLeft", "", "", "", "", "", "1.0", "1.0", ""],
        ["p1", "1210", "up", "i", "KeyI", "", "", "", "", "", "1.0", "1.0", ""],
        ["p1", "1300", "down", "a", "KeyA", "", "", "", "", "", "1.0", "1.0", ""],
        ["p1", "1390", "up", "a", "KeyA", "", "", "", "", "", "2.0", "2.0", ""],
        ["p1", "1500", "down", "Backspace", "Backspace", "", "", "", "", "", "2.0", "2.0", ""],
        ["p1", "2000", "down", "Backspace", "Backspace", "", "", "", "", "True", "1.0", "1.0", ""],
        ["p1", "2050", "down", "Backspace", "Backspace", "", "", "", "", "True", "0.0", "0.0", ""],
        ["p1", "2070", "up", "Backspace", "Backspace", "", "", "", "", "", "0.0", "0.0", ""],
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)

    by_pid, counts = parse_kupa_file(csv_path, spec)
    evs = by_pid["p1"]
    assert counts["stripped_modifiers"] == 1
    assert counts["reconstructed_bs_repeats"] == 2
    assert len(evs) == 5  # I, a, BS(initial), BS(rep1), BS(rep2)
    assert evs[0].key_code == "KeyI" and evs[0].is_shifted == 1 and evs[0].up_ms - evs[0].down_ms == 110.0
    assert evs[2].kind == "backspace" and evs[2].up_ms - evs[2].down_ms == 500.0
    assert evs[3].kind == "backspace" and evs[3].down_ms == 2000.0 and evs[3].up_ms - evs[3].down_ms == 494.0
    assert evs[4].kind == "backspace" and evs[4].down_ms == 2050.0 and evs[4].up_ms - evs[4].down_ms == 44.0


def test_clean_and_segment_thresholds_and_author_hash_stability():
    events = [
        RawKeyEvent(100, 200, "character", "a", "KeyA", 0),
        RawKeyEvent(250, 340, "character", "b", "KeyB", 0),
        RawKeyEvent(16000, 16100, "character", "c", "KeyC", 0),  # >15s IKI cut (kept in new seg!)
        RawKeyEvent(16150, 16150, "character", "d", "KeyD", 0),  # dwell == 0 -> dropped & cut
        RawKeyEvent(16300, 16400, "character", "e", "KeyE", 0),
        RawKeyEvent(16300, 16390, "character", "f", "KeyF", 0),  # iki == 0 -> clamped to 1.0
        RawKeyEvent(16600, 18500, "character", "g", "KeyG", 0),  # dwell > 1500 -> dropped & cut
    ]
    segs, counts = clean_and_segment_events(events)
    assert counts["long_iki_cuts"] == 1
    assert counts["dropped_zero_dwell"] == 1
    assert counts["clamped_zero_iki"] == 1
    assert counts["dropped_long_dwell"] == 1
    assert len(segs) == 3
    assert [s.character for s in segs[0]] == ["a", "b"]
    assert [s.character for s in segs[1]] == ["c"]
    assert [s.character for s in segs[2]] == ["e", "f"]
    assert segs[2][1].iki_ms == 1.0 and segs[2][1].iki_valid

    s1 = assign_author_split("klicke", "author_123", (0.8, 0.1, 0.1))
    s2 = assign_author_split("klicke", "author_123", (0.8, 0.1, 0.1))
    assert s1 == s2 and s1 in {"train", "val", "test"}

    spec = load_model_spec()
    assert abs(compute_active_wpm([150.0, 150.0, 5000.0], spec) - 80.0) < 1e-6


def test_raw_excerpts_etl_align_with_spec_section0_baselines(tmp_path: Path):
    aalto_rep = run_aalto_etl(
        files=[RAW_DIR / "aalto-participant.txt"],
        out_dir=tmp_path / "aalto",
        max_len=128,
        smoke_split=True,
    )
    a_metrics = aalto_rep["metrics"]
    # Spec Section 0: Aalto ROR ~ 66.4%, IKI p50 ~ 112ms, Dwell p50 ~ 128ms
    assert 0.60 <= a_metrics["rollover_rate"] <= 0.72
    assert 100.0 <= a_metrics["iki_quantiles_ms"]["p50"] <= 125.0
    assert 118.0 <= a_metrics["dwell_quantiles_ms"]["p50"] <= 138.0
    assert a_metrics["corr_log_iki_dwell_same_step"] < 0.0

    klicke_rep = run_klicke_etl(
        writing_files=[("10010800", RAW_DIR / "klicke-writing.csv")],
        copy_files=[("10010800", RAW_DIR / "klicke-copy-transcription.csv")],
        out_dir=tmp_path / "klicke",
        seq_len=256,
        stride=128,
        smoke_split=True,
    )
    kw = klicke_rep["metrics_compose"]
    # Spec Section 0: KLiCKe writing ROR ~ 27.5%, IKI p50 ~ 199ms, Dwell p99 ~ 240ms
    assert 0.22 <= kw["rollover_rate"] <= 0.34
    assert 180.0 <= kw["iki_quantiles_ms"]["p50"] <= 220.0
    assert 210.0 <= kw["dwell_quantiles_ms"]["p99"] <= 280.0
    assert kw["backspace_run_median_iki_ms"]["1"] > 400.0
    assert kw["backspace_run_median_iki_ms"]["4"] < 100.0

    kupa_rep = run_kupa_etl(
        task1_files=[RAW_DIR / "kupa-task1-prefix.csv"],
        task2_files=[RAW_DIR / "kupa-task2-prefix.csv"],
        out_dir=tmp_path / "kupa",
    )
    # KUPA must be strictly in test split (zero train/val).
    assert kupa_rep["splits"]["train"]["num_sequences"] == 0
    assert kupa_rep["splits"]["val"]["num_sequences"] == 0
    assert kupa_rep["splits"]["test"]["num_sequences"] > 0
    kt1 = kupa_rep["metrics_task1_copy"]
    kt2 = kupa_rep["metrics_task2_compose"]
    # Spec Section 0: KUPA Task1/Task2 Dwell p50 ~ 88ms, IKI p50 ~ 160-168ms, ROR ~ 15.9-17.4%
    assert 80.0 <= kt1["dwell_quantiles_ms"]["p50"] <= 96.0
    assert 80.0 <= kt2["dwell_quantiles_ms"]["p50"] <= 96.0
    assert 145.0 <= kt1["iki_quantiles_ms"]["p50"] <= 185.0
    assert 150.0 <= kt2["iki_quantiles_ms"]["p50"] <= 190.0
    assert 0.12 <= kt1["rollover_rate"] <= 0.22
    assert 0.12 <= kt2["rollover_rate"] <= 0.22
    assert kt2["iki_quantiles_ms"]["p99"] > kt1["iki_quantiles_ms"]["p99"] * 1.5


def test_stats_accumulator_bounded_reservoir_and_online_pearson():
    rng = np.random.default_rng(123)
    # 1. Exact agreement when N <= max_samples
    small_seg: list[CleanedStep] = []
    for i in range(120):
        kind = "backspace" if (i % 15 in (10, 11, 12)) else "character"
        iki = 0.0 if i == 0 else float(rng.lognormal(mean=4.8, sigma=0.45))
        dwell = float(rng.lognormal(mean=4.5, sigma=0.25) - 0.15 * (iki if i > 0 else 0.0))
        dwell = max(25.0, min(400.0, dwell))
        small_seg.append(
            CleanedStep(
                kind=kind,
                character=None if kind == "backspace" else "a",
                key_code="Backspace" if kind == "backspace" else "KeyA",
                is_shifted=0,
                iki_ms=iki,
                dwell_ms=dwell,
                iki_valid=(i > 0),
            )
        )

    acc_small = StatsAccumulator(max_samples=200_000, seed=42)
    acc_small.add_segment(small_seg)
    acc_small.add_active_wpm(82.5)
    summary_small = acc_small.summary()

    valid_ikis = [s.iki_ms for s in small_seg if s.iki_valid]
    dwells = [s.dwell_ms for s in small_seg]
    log_i = np.log(np.maximum(1.0, valid_ikis))
    log_d_same = np.log(np.maximum(1.0, [s.dwell_ms for s in small_seg if s.iki_valid]))
    log_d_prev = np.log(np.maximum(1.0, [small_seg[i - 1].dwell_ms for i in range(1, len(small_seg))]))
    ro_exact = sum(1 for i in range(1, len(small_seg)) if small_seg[i - 1].dwell_ms > small_seg[i].iki_ms)

    assert summary_small["rollover_count"] == ro_exact
    assert summary_small["rollover_total"] == len(small_seg) - 1
    assert summary_small["iki_quantiles_ms"]["p50"] == round(float(np.percentile(valid_ikis, 50)), 2)
    assert summary_small["iki_quantiles_ms"]["p99"] == round(float(np.percentile(valid_ikis, 99)), 2)
    assert summary_small["iki_quantiles_ms"]["max"] == round(float(max(valid_ikis)), 2)
    assert summary_small["corr_log_iki_dwell_same_step"] == round(float(np.corrcoef(log_i, log_d_same)[0, 1]), 4)
    assert summary_small["corr_log_iki_prev_dwell"] == round(float(np.corrcoef(log_i, log_d_prev)[0, 1]), 4)

    # 2. Bounded memory reservoir when N > max_samples (exact count, max, ROR, and Pearson)
    large_seg: list[CleanedStep] = []
    for i in range(6000):
        iki = 0.0 if i == 0 else float(rng.lognormal(mean=4.9, sigma=0.5))
        dwell = float(max(20.0, min(600.0, 95.0 + 0.1 * iki + rng.normal(0.0, 15.0))))
        large_seg.append(
            CleanedStep(
                kind="character",
                character="a",
                key_code="KeyA",
                is_shifted=0,
                iki_ms=iki,
                dwell_ms=dwell,
                iki_valid=(i > 0),
            )
        )
    acc_bounded = StatsAccumulator(max_samples=500, seed=42)
    acc_bounded.add_segment(large_seg)
    s_b = acc_bounded.summary()

    assert len(acc_bounded._valid_ikis.samples) == 500
    assert len(acc_bounded._dwells.samples) == 500
    assert s_b["iki_quantiles_ms"]["count"] == 5999
    assert s_b["dwell_quantiles_ms"]["count"] == 6000
    assert s_b["iki_quantiles_ms"]["max"] == round(max(s.iki_ms for s in large_seg[1:]), 2)
    assert s_b["dwell_quantiles_ms"]["max"] == round(max(s.dwell_ms for s in large_seg), 2)

    exact_li = np.log(np.maximum(1.0, [s.iki_ms for s in large_seg[1:]]))
    exact_ld_same = np.log(np.maximum(1.0, [s.dwell_ms for s in large_seg[1:]]))
    exact_ld_prev = np.log(np.maximum(1.0, [s.dwell_ms for s in large_seg[:-1]]))
    assert s_b["corr_log_iki_dwell_same_step"] == round(float(np.corrcoef(exact_li, exact_ld_same)[0, 1]), 4)
    assert s_b["corr_log_iki_prev_dwell"] == round(float(np.corrcoef(exact_li, exact_ld_prev)[0, 1]), 4)

    ro_large = sum(1 for i in range(1, len(large_seg)) if large_seg[i - 1].dwell_ms > large_seg[i].iki_ms)
    assert s_b["rollover_rate"] == round(ro_large / 5999, 4)

    # Reservoir median stays close to full-sample median
    exact_p50 = float(np.percentile([s.iki_ms for s in large_seg[1:]], 50))
    assert abs(math.log(s_b["iki_quantiles_ms"]["p50"]) - math.log(exact_p50)) < 0.15


def test_shard_writer_manifest_task_mode_counts(tmp_path: Path):
    writer = ShardWriter(out_dir=tmp_path / "shards", dataset_name="mixed", max_tokens_per_shard=10)
    for i, tm in enumerate((0, 0, 1, 1, 1, 0)):
        rec = SequenceRecord(
            cat_ids=np.zeros((6, 12), dtype=np.uint8),
            cont_feats=np.zeros((6, 28), dtype=np.float32),
            iki_ms=np.full((6,), 120.0, dtype=np.float32),
            dwell_ms=np.full((6,), 90.0, dtype=np.float32),
            iki_valid=np.asarray([0, 1, 1, 1, 1, 1], dtype=np.uint8),
            task_mode_id=tm,
            active_wpm=70.0,
        )
        writer.add("train" if i < 5 else "val", rec)

    manifest = writer.finalize(participant_splits={"a": "train"}, report={"ok": True})
    train_info = manifest["splits"]["train"]
    assert train_info["num_sequences"] == 5
    assert train_info["task_mode_counts"] == {"0": 2, "1": 3}
    assert len(train_info["shards"]) == 3
    assert train_info["shards"][0]["task_mode_counts"] == {"0": 2, "1": 0}
    assert train_info["shards"][1]["task_mode_counts"] == {"0": 0, "1": 2}
    assert train_info["shards"][2]["task_mode_counts"] == {"0": 0, "1": 1}
    assert manifest["splits"]["val"]["task_mode_counts"] == {"0": 1, "1": 0}


def test_aalto_direct_zip_streaming_and_limit_participants(tmp_path: Path):
    # Prepare directory mode vs direct ZIP streaming mode with metadata QWERTY/AZERTY filtering.
    raw_lines = (RAW_DIR / "aalto-participant.txt").read_text(encoding="utf-8").splitlines()
    header = raw_lines[0]
    p2_lines = [header] + [line.replace("100001\t", "999999\t", 1) for line in raw_lines[1:40]]
    p3_azerty = [header] + [line.replace("100001\t", "888888\t", 1) for line in raw_lines[1:40]]

    # Official Keystrokes.zip uses lowercase 'qwerty' under column LAYOUT (readme called it KEYBOARD_LAYOUT).
    meta_text = "\n".join([
        "PARTICIPANT_ID\tLAYOUT\tKEYBOARD_TYPE",
        "100001\tqwerty\tlaptop",
        "999999\tqwerty\tfull",
        "888888\tazerty\tfull",
    ]) + "\n"

    # Also verify legacy KEYBOARD_LAYOUT header fallback works.
    legacy_meta = "PARTICIPANT_ID\tKEYBOARD_LAYOUT\tKEYBOARD_TYPE\n100001\tQWERTY\tlaptop\n"
    assert load_allowed_aalto_participants_from_stream(io.StringIO(legacy_meta)) == {"100001"}

    in_dir = tmp_path / "aalto_dir"
    in_dir.mkdir()
    (in_dir / "metadata_participants.txt").write_text(meta_text, encoding="utf-8")
    (in_dir / "100001_keystrokes.txt").write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    (in_dir / "999999_keystrokes.txt").write_text("\n".join(p2_lines) + "\n", encoding="utf-8")
    (in_dir / "888888_keystrokes.txt").write_text("\n".join(p3_azerty) + "\n", encoding="utf-8")

    zip_path = tmp_path / "Keystrokes.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("Keystrokes/files/metadata_participants.txt", meta_text)
        zf.writestr("Keystrokes/files/100001_keystrokes.txt", "\n".join(raw_lines) + "\n")
        zf.writestr("Keystrokes/files/999999_keystrokes.txt", "\n".join(p2_lines) + "\n")
        zf.writestr("Keystrokes/files/888888_keystrokes.txt", "\n".join(p3_azerty) + "\n")

    rep_dir = run_aalto_etl(
        files=sorted(in_dir.glob("*_keystrokes.txt")),
        out_dir=tmp_path / "out_dir",
        metadata_path=in_dir / "metadata_participants.txt",
        max_len=128,
    )
    rep_zip = run_aalto_etl(
        zip_file=zip_path,
        out_dir=tmp_path / "out_zip",
        max_len=128,
    )

    assert rep_zip["metadata_filtered"] is True
    assert rep_zip["num_participants"] == 2  # 888888 AZERTY excluded
    assert rep_zip["num_participants"] == rep_dir["num_participants"]
    assert rep_zip["num_segments"] == rep_dir["num_segments"]
    assert rep_zip["counters"] == rep_dir["counters"]
    assert rep_zip["metrics"] == rep_dir["metrics"]
    for split in ("train", "val", "test"):
        assert rep_zip["splits"][split]["num_sequences"] == rep_dir["splits"][split]["num_sequences"]
        assert rep_zip["splits"][split]["num_tokens"] == rep_dir["splits"][split]["num_tokens"]

    # Verify --limit-participants caps processed kept participants
    rep_lim = run_aalto_etl(
        zip_file=zip_path,
        out_dir=tmp_path / "out_lim",
        max_len=128,
        limit_participants=1,
    )
    assert rep_lim["num_participants"] == 1

    # Verify empty-match metadata fails loudly instead of writing 0 shards
    bad_meta = tmp_path / "bad_meta.txt"
    bad_meta.write_text("PARTICIPANT_ID\tLAYOUT\tKEYBOARD_TYPE\n888888\tazerty\tfull\n", encoding="utf-8")
    with pytest.raises(ValueError, match="matched 0"):
        run_aalto_etl(zip_file=zip_path, metadata_path=bad_meta, out_dir=tmp_path / "out_bad")


def test_klicke_direct_zip_streaming_excludes_typing1(tmp_path: Path):
    w_zip = tmp_path / "WritingTask.zip"
    c_zip = tmp_path / "TypingTests.zip"
    with zipfile.ZipFile(w_zip, "w") as zf:
        zf.write(RAW_DIR / "klicke-writing.csv", "WritingTask/keystrokelogs/csv/10010800.csv")
        # Non-keystroke summary CSV outside keystrokelogs should be ignored automatically
        zf.writestr("WritingTask/summary_meta.csv", "ParticipantID,Score\n10010800,10\n")
    with zipfile.ZipFile(c_zip, "w") as zf:
        zf.write(RAW_DIR / "klicke-copy-transcription.csv", "TypingTests/csv/10010800_TYPING3_1.csv")
        # TYPING1 alternating-key log MUST be strictly excluded
        zf.write(RAW_DIR / "klicke-copy.csv", "TypingTests/csv/10010800_TYPING1.csv")

    rep_files = run_klicke_etl(
        writing_files=[("10010800", RAW_DIR / "klicke-writing.csv")],
        copy_files=[("10010800", RAW_DIR / "klicke-copy-transcription.csv")],
        out_dir=tmp_path / "klicke_files",
        seq_len=256,
        stride=128,
        smoke_split=True,
    )
    rep_zips = run_klicke_etl(
        writing_zip=w_zip,
        copy_zip=c_zip,
        out_dir=tmp_path / "klicke_zips",
        seq_len=256,
        stride=128,
        smoke_split=True,
    )

    assert rep_zips["writing_files"] == 1
    assert rep_zips["copy_files"] == 1
    assert rep_zips["counters"] == rep_files["counters"]
    assert rep_zips["metrics_all"] == rep_files["metrics_all"]
    assert rep_zips["metrics_compose"] == rep_files["metrics_compose"]
    assert rep_zips["metrics_copy"] == rep_files["metrics_copy"]
    for split in ("train", "val", "test"):
        assert rep_zips["splits"][split]["num_sequences"] == rep_files["splits"][split]["num_sequences"]
        assert rep_zips["splits"][split]["num_tokens"] == rep_files["splits"][split]["num_tokens"]
        assert rep_zips["splits"][split]["task_mode_counts"] == rep_files["splits"][split]["task_mode_counts"]


def test_kupa_streaming_interleaved_and_contiguous_equivalence(tmp_path: Path):
    spec = load_model_spec()
    header = ["id", "time", "type", "key", "key_code", "alt_key", "ctrl_key", "meta_key", "shift_key", "is_repeat", "range_start", "range_end", "text"]
    p1_rows = [
        ["pA", "1000", "down", "a", "KeyA", "", "", "", "", "", "0.0", "0.0", ""],
        ["pA", "1090", "up", "a", "KeyA", "", "", "", "", "", "1.0", "1.0", ""],
        ["pA", "1210", "down", "b", "KeyB", "", "", "", "", "", "1.0", "1.0", ""],
        ["pA", "1300", "up", "b", "KeyB", "", "", "", "", "", "2.0", "2.0", ""],
        ["pA", "1450", "down", "c", "KeyC", "", "", "", "", "", "2.0", "2.0", ""],
        ["pA", "1530", "up", "c", "KeyC", "", "", "", "", "", "3.0", "3.0", ""],
    ]
    p2_rows = [
        ["pB", "2000", "down", "x", "KeyX", "", "", "", "", "", "0.0", "0.0", ""],
        ["pB", "2100", "up", "x", "KeyX", "", "", "", "", "", "1.0", "1.0", ""],
        ["pB", "2250", "down", "y", "KeyY", "", "", "", "", "", "1.0", "1.0", ""],
        ["pB", "2340", "up", "y", "KeyY", "", "", "", "", "", "2.0", "2.0", ""],
    ]

    contig_csv = tmp_path / "kupa_contig.csv"
    interleaved_csv = tmp_path / "kupa_interleaved.csv"

    with contig_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(p1_rows + p2_rows)

    interleaved_rows = [
        p1_rows[0], p2_rows[0], p1_rows[1], p2_rows[1],
        p1_rows[2], p1_rows[3], p2_rows[2], p1_rows[4], p2_rows[3], p1_rows[5],
    ]
    with interleaved_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(interleaved_rows)

    ev_c, cnt_c = parse_kupa_file(contig_csv, spec)
    ev_i, cnt_i = parse_kupa_file(interleaved_csv, spec)
    assert cnt_c == cnt_i
    assert len(ev_c["pA"]) == len(ev_i["pA"]) == 3
    assert len(ev_c["pB"]) == len(ev_i["pB"]) == 2

    rep_c = run_kupa_etl(task1_files=[contig_csv], task2_files=[], out_dir=tmp_path / "out_c")
    rep_i = run_kupa_etl(task1_files=[interleaved_csv], task2_files=[], out_dir=tmp_path / "out_i")

    assert rep_c["splits"]["train"]["num_sequences"] == 0
    assert rep_c["splits"]["val"]["num_sequences"] == 0
    assert rep_i["splits"]["train"]["num_sequences"] == 0
    assert rep_i["splits"]["val"]["num_sequences"] == 0
    assert rep_c["splits"]["test"]["num_sequences"] == rep_i["splits"]["test"]["num_sequences"] == 2
    assert rep_c["metrics_all"] == rep_i["metrics_all"]
