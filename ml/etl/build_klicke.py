"""KLiCKe ETL builder: WritingTask (compose) + TYPING3_1 (copy), strict author fold isolation."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from typing import Any, TextIO

from ml.etl.common import (
    RawKeyEvent,
    ShardWriter,
    StatsAccumulator,
    assign_author_split,
    build_segment_records,
    clean_and_segment_events,
    compute_active_wpm,
)
from ml.features import CompiledSpec, load_model_spec

_KLICKE_EXTRA_MODS = frozenset({
    "LShiftKey",
    "RShiftKey",
    "LControlKey",
    "RControlKey",
    "ControlKey",
    "LMenu",
    "RMenu",
    "Menu",
    "Capital",
    "LWin",
    "RWin",
})


def infer_klicke_participant_id(path: Path) -> str:
    stem = path.stem
    if "_" in stem:
        return stem.split("_", 1)[0]
    return stem


def parse_klicke_stream(
    fh: TextIO,
    spec: CompiledSpec,
) -> tuple[list[RawKeyEvent], dict[str, int]]:
    counters = {
        "raw_rows": 0,
        "malformed_rows": 0,
        "stripped_modifiers": 0,
        "pointer_or_nonprod_cuts": 0,
        "cursor_jump_cuts": 0,
        "unmapped_or_nav_cuts": 0,
    }
    events: list[RawKeyEvent] = []
    pending_break = False
    expected_cursor: int | None = None

    reader = csv.DictReader(fh)
    for row in reader:
        counters["raw_rows"] += 1
        down_ev = (row.get("DownEvent") or "").strip() if (row.get("DownEvent") or "") != " " else " "
        # Preserve literal space if DownEvent happened to be ' ', though KLiCKe uses 'Space'
        raw_down_ev = row.get("DownEvent") or ""
        activity = (row.get("Activity") or "").strip()
        text_change = row.get("TextChange") or ""

        try:
            down_t = float(row["DownTime"])
            up_t = float(row["UpTime"])
        except (KeyError, TypeError, ValueError):
            counters["malformed_rows"] += 1
            pending_break = True
            expected_cursor = None
            continue

        try:
            cursor_pos = int(float(row["CursorPosition"]))
        except (KeyError, TypeError, ValueError):
            cursor_pos = -1

        if down_ev in spec.modifier_codes or down_ev in _KLICKE_EXTRA_MODS:
            counters["stripped_modifiers"] += 1
            continue

        if "click" in down_ev.lower() or activity not in {"Input", "Remove/Cut"}:
            counters["pointer_or_nonprod_cuts"] += 1
            pending_break = True
            expected_cursor = cursor_pos if cursor_pos >= 0 else None
            continue

        # Reject multi-char TextChange (paste/auto-replace) except Enter's '\n' literal.
        if activity == "Input" and down_ev != "Enter" and len(text_change) > 1 and text_change != "NoChange":
            counters["unmapped_or_nav_cuts"] += 1
            pending_break = True
            expected_cursor = cursor_pos if cursor_pos >= 0 else None
            continue

        ev: RawKeyEvent | None = None
        if activity == "Remove/Cut" and down_ev == "Backspace":
            if expected_cursor is not None and cursor_pos >= 0 and cursor_pos != expected_cursor - 1:
                counters["cursor_jump_cuts"] += 1
                pending_break = True
            ev = RawKeyEvent(
                down_ms=down_t,
                up_ms=up_t,
                kind="backspace",
                character=None,
                key_code="Backspace",
                is_shifted=0,
                break_before=pending_break,
            )
        elif activity == "Input":
            if down_ev == "Enter":
                if expected_cursor is not None and cursor_pos >= 0 and cursor_pos != expected_cursor + 1:
                    counters["cursor_jump_cuts"] += 1
                    pending_break = True
                ev = RawKeyEvent(
                    down_ms=down_t,
                    up_ms=up_t,
                    kind="enter",
                    character=None,
                    key_code="Enter",
                    is_shifted=0,
                    break_before=pending_break,
                )
            elif down_ev == "Space" or raw_down_ev == " ":
                if expected_cursor is not None and cursor_pos >= 0 and cursor_pos != expected_cursor + 1:
                    counters["cursor_jump_cuts"] += 1
                    pending_break = True
                ev = RawKeyEvent(
                    down_ms=down_t,
                    up_ms=up_t,
                    kind="character",
                    character=" ",
                    key_code="Space",
                    is_shifted=0,
                    break_before=pending_break,
                )
            elif len(raw_down_ev) == 1 and raw_down_ev in spec.char_to_physical:
                if expected_cursor is not None and cursor_pos >= 0 and cursor_pos != expected_cursor + 1:
                    counters["cursor_jump_cuts"] += 1
                    pending_break = True
                code, shifted = spec.char_to_physical[raw_down_ev]
                ev = RawKeyEvent(
                    down_ms=down_t,
                    up_ms=up_t,
                    kind="character",
                    character=raw_down_ev,
                    key_code=code,
                    is_shifted=shifted,
                    break_before=pending_break,
                )

        if ev is None:
            counters["unmapped_or_nav_cuts"] += 1
            pending_break = True
            expected_cursor = cursor_pos if cursor_pos >= 0 else None
            continue

        events.append(ev)
        pending_break = False
        expected_cursor = cursor_pos if cursor_pos >= 0 else None

    return events, counters


def parse_klicke_file(
    path: Path,
    spec: CompiledSpec,
) -> tuple[list[RawKeyEvent], dict[str, int]]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        return parse_klicke_stream(fh, spec)


def _iter_valid_csv_members(zf: zipfile.ZipFile) -> list[tuple[PurePosixPath, zipfile.ZipInfo]]:
    members: list[tuple[PurePosixPath, zipfile.ZipInfo]] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        posix = PurePosixPath(info.filename)
        if "__MACOSX" in posix.parts or posix.name.startswith("._") or posix.name.startswith("."):
            continue
        if posix.name.lower().endswith(".csv"):
            members.append((posix, info))
    return members


def _index_writing_zip(zf: zipfile.ZipFile) -> list[tuple[str, zipfile.ZipInfo]]:
    members = _iter_valid_csv_members(zf)
    has_keystrokelogs = any("keystrokelogs" in posix.parts for posix, _ in members)
    selected: list[tuple[str, zipfile.ZipInfo]] = []
    for posix, info in members:
        if has_keystrokelogs and "keystrokelogs" not in posix.parts:
            continue
        pid = infer_klicke_participant_id(Path(posix.name))
        selected.append((pid, info))
    selected.sort(key=lambda item: (item[0], item[1].filename))
    return selected


def _index_copy_zip(zf: zipfile.ZipFile) -> list[tuple[str, zipfile.ZipInfo]]:
    members = _iter_valid_csv_members(zf)
    selected: list[tuple[str, zipfile.ZipInfo]] = []
    for posix, info in members:
        upper_name = posix.name.upper()
        # Strictly exclude TYPING1 alternating-key tests.
        if "TYPING1" in upper_name or not upper_name.endswith("_TYPING3_1.CSV"):
            continue
        pid = infer_klicke_participant_id(Path(posix.name))
        selected.append((pid, info))
    selected.sort(key=lambda item: (item[0], item[1].filename))
    return selected


def run_klicke_etl(
    writing_files: list[tuple[str, Path]] | None = None,
    copy_files: list[tuple[str, Path]] | None = None,
    out_dir: Path | None = None,
    seq_len: int = 256,
    stride: int = 128,
    smoke_split: bool = False,
    spec_path: Path | None = None,
    writing_zip: Path | None = None,
    copy_zip: Path | None = None,
    log_every: int = 200,
) -> dict[str, Any]:
    if out_dir is None:
        raise ValueError("out_dir must be provided")
    w_files = list(writing_files or [])
    c_files = list(copy_files or [])
    if not w_files and not c_files and writing_zip is None and copy_zip is None:
        raise ValueError("Provide KLiCKe writing/copy files or zip archives")

    spec = load_model_spec(spec_path)
    out_path = Path(out_dir)
    writer = ShardWriter(out_dir=out_path, dataset_name="klicke")
    stats_by_mode = {"compose": StatsAccumulator(), "copy": StatsAccumulator()}
    stats_all = StatsAccumulator()

    # Each entry: (task_mode, kind, source_ref) where kind in {"file", "wzip", "czip"}
    by_participant: dict[str, list[tuple[str, str, Any]]] = defaultdict(list)
    for pid, p in w_files:
        by_participant[pid].append(("compose", "file", p))
    for pid, p in c_files:
        by_participant[pid].append(("copy", "file", p))

    writing_count = len(w_files)
    copy_count = len(c_files)

    participant_splits: dict[str, str] = {}
    agg_counts: dict[str, int] = defaultdict(int)
    num_sessions = 0
    num_segments = 0
    seg_counter = 0
    t0 = time.perf_counter()

    with ExitStack() as stack:
        w_zf = stack.enter_context(zipfile.ZipFile(writing_zip, "r")) if writing_zip is not None else None
        c_zf = stack.enter_context(zipfile.ZipFile(copy_zip, "r")) if copy_zip is not None else None

        if w_zf is not None:
            w_entries = _index_writing_zip(w_zf)
            writing_count += len(w_entries)
            for pid, info in w_entries:
                by_participant[pid].append(("compose", "wzip", info))

        if c_zf is not None:
            c_entries = _index_copy_zip(c_zf)
            copy_count += len(c_entries)
            for pid, info in c_entries:
                by_participant[pid].append(("copy", "czip", info))

        single_author_smoke = smoke_split and len(by_participant) == 1
        sorted_pids = sorted(by_participant.keys())

        for p_idx, pid in enumerate(sorted_pids, start=1):
            tasks = by_participant[pid]
            author_split = assign_author_split("klicke", pid, (0.8, 0.1, 0.1))
            participant_splits[pid] = "smoke_mixed" if single_author_smoke else author_split

            for task_mode, src_kind, ref in tasks:
                num_sessions += 1
                if src_kind == "file":
                    raw_events, p_counts = parse_klicke_file(ref, spec)
                elif src_kind == "wzip":
                    assert w_zf is not None
                    with w_zf.open(ref, "r") as raw_member:
                        with io.TextIOWrapper(
                            raw_member, encoding="utf-8-sig", errors="replace", newline=""
                        ) as txt_member:
                            raw_events, p_counts = parse_klicke_stream(txt_member, spec)
                else:
                    assert c_zf is not None
                    with c_zf.open(ref, "r") as raw_member:
                        with io.TextIOWrapper(
                            raw_member, encoding="utf-8-sig", errors="replace", newline=""
                        ) as txt_member:
                            raw_events, p_counts = parse_klicke_stream(txt_member, spec)

                for k, v in p_counts.items():
                    agg_counts[k] += v

                segs, c_counts = clean_and_segment_events(raw_events)
                del raw_events
                for k, v in c_counts.items():
                    agg_counts[k] += v

                valid_segs = [seg for seg in segs if len(seg) >= 2]
                del segs
                valid_ikis = [st.iki_ms for seg in valid_segs for st in seg if st.iki_valid]
                active_wpm = compute_active_wpm(valid_ikis, spec)
                del valid_ikis
                stats_by_mode[task_mode].add_active_wpm(active_wpm)
                stats_all.add_active_wpm(active_wpm)

                for seg in valid_segs:
                    num_segments += 1
                    stats_by_mode[task_mode].add_segment(seg)
                    stats_all.add_segment(seg)
                    records = build_segment_records(
                        seg,
                        active_wpm=active_wpm,
                        task_mode=task_mode,
                        spec=spec,
                        max_len=seq_len,
                        stride=stride,
                    )
                    for rec in records:
                        if single_author_smoke:
                            mod = seg_counter % 10
                            split = "val" if mod == 8 else ("test" if mod == 9 else "train")
                            seg_counter += 1
                        else:
                            split = author_split
                        writer.add(split, rec)
                del valid_segs

            if log_every > 0 and p_idx % log_every == 0:
                elapsed = time.perf_counter() - t0
                print(
                    f"[klicke-etl] participants={p_idx}/{len(sorted_pids)} "
                    f"kept_steps={agg_counts['kept_steps']} elapsed={elapsed:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

    raw_rows = agg_counts["raw_rows"]
    kept_steps = agg_counts["kept_steps"]
    drop_rate = round(1.0 - (kept_steps / raw_rows), 4) if raw_rows > 0 else 0.0

    report = {
        "dataset": "klicke",
        "writing_files": writing_count,
        "copy_files": copy_count,
        "num_participants": len(by_participant),
        "num_sessions": num_sessions,
        "num_segments": num_segments,
        "counters": dict(agg_counts),
        "drop_rate_vs_raw_rows": drop_rate,
        "metrics_all": stats_all.summary(),
        "metrics_compose": stats_by_mode["compose"].summary(),
        "metrics_copy": stats_by_mode["copy"].summary(),
    }
    manifest = writer.finalize(participant_splits=participant_splits, report=report)
    report["splits"] = manifest["splits"]
    (out_path / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build KLiCKe shards (WritingTask + TYPING3_1)")
    parser.add_argument("--writing-dir", type=Path, help="Directory of WritingTask CSVs")
    parser.add_argument("--copy-dir", type=Path, help="Directory of TypingTests CSVs (selects *_TYPING3_1.csv)")
    parser.add_argument("--writing-zip", type=Path, help="WritingTask.zip to stream directly without extracting")
    parser.add_argument("--copy-zip", type=Path, help="TypingTests.zip to stream directly (excludes TYPING1)")
    parser.add_argument("--writing-file", type=Path, help="Single WritingTask CSV (smoke mode)")
    parser.add_argument("--copy-file", type=Path, help="Single TYPING3_1 CSV (smoke mode)")
    parser.add_argument("--participant-id", type=str, default="klicke-smoke-001", help="Participant ID for single-file mode")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--smoke-split", action="store_true")
    parser.add_argument("--spec", type=Path, default=None)
    args = parser.parse_args()

    writing_files: list[tuple[str, Path]] = []
    copy_files: list[tuple[str, Path]] = []

    if args.writing_file:
        writing_files.append((args.participant_id, args.writing_file))
    if args.copy_file:
        copy_files.append((args.participant_id, args.copy_file))
    if args.writing_dir:
        for p in sorted(args.writing_dir.glob("*.csv")):
            writing_files.append((infer_klicke_participant_id(p), p))
    if args.copy_dir:
        for p in sorted(args.copy_dir.glob("*_TYPING3_1.csv")):
            # Strictly exclude TYPING1 alternating-key tests.
            if "TYPING1" in p.name:
                continue
            copy_files.append((infer_klicke_participant_id(p), p))

    if not writing_files and not copy_files and not args.writing_zip and not args.copy_zip:
        raise SystemExit("Provide KLiCKe writing/copy files, directories, or ZIP archives")

    report = run_klicke_etl(
        writing_files=writing_files,
        copy_files=copy_files,
        out_dir=args.out_dir,
        seq_len=args.seq_len,
        stride=args.stride,
        smoke_split=args.smoke_split,
        spec_path=args.spec,
        writing_zip=args.writing_zip,
        copy_zip=args.copy_zip,
        log_every=args.log_every,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
