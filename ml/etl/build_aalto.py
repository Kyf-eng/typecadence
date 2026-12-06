"""Aalto 136M ETL builder: QWERTY/full-laptop filtering, modifier stripping, sentence packing."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import zipfile
from collections import defaultdict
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

_AALTO_MOD_NAMES = frozenset({
    "SHIFT",
    "CAPS_LOCK",
    "CAPSLOCK",
    "CTRL",
    "CONTROL",
    "ALT",
    "META",
    "ALTGR",
    "ALTGRAPH",
    "OS",
    "FN",
})


def _code_to_default_char(code: str, spec: CompiledSpec) -> str | None:
    for ch, (mapped_code, shifted) in spec.char_to_physical.items():
        if mapped_code == code and shifted == 0:
            return ch
    return None


def load_allowed_aalto_participants_from_stream(fh: TextIO) -> set[str]:
    allowed: set[str] = set()
    reader = csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
    for row in reader:
        pid = (row.get("PARTICIPANT_ID") or "").strip()
        layout = (row.get("LAYOUT") or row.get("KEYBOARD_LAYOUT") or "").strip().upper()
        kb_type = (row.get("KEYBOARD_TYPE") or "").strip().lower()
        if pid and layout == "QWERTY" and kb_type in {"full", "laptop"}:
            allowed.add(pid)
    return allowed


def _should_skip_aalto_source(filename: str, allowed: set[str] | None) -> bool:
    if allowed is None:
        return False
    name = PurePosixPath(filename).name
    if not name.endswith("_keystrokes.txt"):
        return False
    stem = name[: -len("_keystrokes.txt")]
    return stem.isdigit() and stem not in allowed


def load_allowed_aalto_participants(metadata_path: Path) -> set[str]:
    with metadata_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        return load_allowed_aalto_participants_from_stream(fh)


def parse_aalto_stream(
    fh: TextIO,
    spec: CompiledSpec,
    allowed_participants: set[str] | None = None,
) -> tuple[dict[str, list[list[RawKeyEvent]]], dict[str, int]]:
    """Parse an Aalto keystrokes TSV stream into per-participant section event lists."""
    by_participant_section: dict[tuple[str, str], list[tuple[float, int, dict[str, str]]]] = defaultdict(list)
    counters = {
        "raw_rows": 0,
        "filtered_non_qwerty_rows": 0,
        "malformed_rows": 0,
        "stripped_modifiers": 0,
        "unmapped_cuts": 0,
    }

    reader = csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
    for row in reader:
        counters["raw_rows"] += 1
        pid = (row.get("PARTICIPANT_ID") or "").strip()
        sid = (row.get("TEST_SECTION_ID") or "").strip()
        if not pid or not sid:
            counters["malformed_rows"] += 1
            continue
        if allowed_participants is not None and pid not in allowed_participants:
            counters["filtered_non_qwerty_rows"] += 1
            continue
        try:
            press_t = float(row["PRESS_TIME"])
            kid = int(float(row.get("KEYSTROKE_ID") or 0))
        except (KeyError, TypeError, ValueError):
            counters["malformed_rows"] += 1
            continue
        by_participant_section[(pid, sid)].append((press_t, kid, row))

    participant_sections: dict[str, list[list[RawKeyEvent]]] = defaultdict(list)
    for (pid, _sid), rows in by_participant_section.items():
        rows.sort(key=lambda item: (item[0], item[1]))
        raw_events: list[RawKeyEvent] = []
        pending_break = False

        for press_t, _kid, row in rows:
            try:
                release_t = float(row["RELEASE_TIME"])
            except (KeyError, TypeError, ValueError):
                counters["malformed_rows"] += 1
                pending_break = True
                continue

            letter = row.get("LETTER") or ""
            kc_str = (row.get("KEYCODE") or "").strip()
            kc_int: int | None = None
            try:
                if kc_str:
                    kc_int = int(float(kc_str))
                    kc_str = str(kc_int)
            except ValueError:
                kc_int = None

            letter_upper = letter.strip().upper()
            if letter_upper in _AALTO_MOD_NAMES or (kc_int is not None and kc_int in spec.modifier_keycodes):
                counters["stripped_modifiers"] += 1
                continue

            ev: RawKeyEvent | None = None
            if letter_upper in {"BKSP", "BACKSPACE"} or kc_str == "8":
                ev = RawKeyEvent(
                    down_ms=press_t,
                    up_ms=release_t,
                    kind="backspace",
                    character=None,
                    key_code="Backspace",
                    is_shifted=0,
                    break_before=pending_break,
                )
            elif letter_upper in {"ENTER", "RETURN"} or kc_str == "13":
                ev = RawKeyEvent(
                    down_ms=press_t,
                    up_ms=release_t,
                    kind="enter",
                    character=None,
                    key_code="Enter",
                    is_shifted=0,
                    break_before=pending_break,
                )
            elif len(letter) == 1 and letter in spec.char_to_physical:
                code, shifted = spec.char_to_physical[letter]
                ev = RawKeyEvent(
                    down_ms=press_t,
                    up_ms=release_t,
                    kind="character",
                    character=letter,
                    key_code=code,
                    is_shifted=shifted,
                    break_before=pending_break,
                )
            elif kc_str in spec.legacy_keycode_to_ansi:
                code = spec.legacy_keycode_to_ansi[kc_str]
                if code == "Backspace":
                    ev = RawKeyEvent(press_t, release_t, "backspace", None, code, 0, pending_break)
                elif code == "Enter":
                    ev = RawKeyEvent(press_t, release_t, "enter", None, code, 0, pending_break)
                else:
                    ch = _code_to_default_char(code, spec)
                    if ch is not None:
                        ev = RawKeyEvent(press_t, release_t, "character", ch, code, 0, pending_break)

            if ev is None:
                counters["unmapped_cuts"] += 1
                pending_break = True
                continue

            raw_events.append(ev)
            pending_break = False

        if raw_events:
            participant_sections[pid].append(raw_events)

    return participant_sections, counters


def parse_aalto_file(
    path: Path,
    spec: CompiledSpec,
    allowed_participants: set[str] | None = None,
) -> tuple[dict[str, list[list[RawKeyEvent]]], dict[str, int]]:
    """Parse an Aalto keystrokes TSV file into per-participant section event lists."""
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        return parse_aalto_stream(fh, spec, allowed_participants=allowed_participants)


def run_aalto_etl(
    files: list[Path] | None = None,
    out_dir: Path | None = None,
    metadata_path: Path | None = None,
    max_len: int = 128,
    smoke_split: bool = False,
    spec_path: Path | None = None,
    zip_file: Path | None = None,
    limit_participants: int | None = None,
    log_every: int = 5000,
) -> dict[str, Any]:
    if out_dir is None:
        raise ValueError("out_dir must be provided")
    file_list = list(files or [])
    if not file_list and zip_file is None:
        raise ValueError("Provide files and/or zip_file for Aalto ETL")

    spec = load_model_spec(spec_path)
    out_path = Path(out_dir)
    writer = ShardWriter(out_dir=out_path, dataset_name="aalto-136m")
    stats = StatsAccumulator()

    participant_splits: dict[str, str] = {}
    agg_counts: dict[str, int] = defaultdict(int)
    num_sessions = 0
    num_segments = 0
    files_processed = 0
    seg_counter = 0
    single_author_smoke: bool | None = None
    t0 = time.perf_counter()

    def _process_parsed_batch(
        parsed: dict[str, list[list[RawKeyEvent]]],
        total_source_count: int,
    ) -> bool:
        nonlocal num_sessions, num_segments, seg_counter, single_author_smoke
        if single_author_smoke is None:
            single_author_smoke = (
                smoke_split
                and total_source_count == 1
                and len(parsed) == 1
                and (limit_participants is None or limit_participants == 1)
            )

        for pid, sections in sorted(parsed.items()):
            if limit_participants is not None and len(participant_splits) >= limit_participants:
                return False

            author_split = assign_author_split("aalto", pid, (0.95, 0.025, 0.025))
            participant_splits[pid] = "smoke_mixed" if single_author_smoke else author_split

            cleaned_sections = []
            valid_ikis: list[float] = []
            for raw_sec in sections:
                num_sessions += 1
                segs, c_counts = clean_and_segment_events(raw_sec)
                for k, v in c_counts.items():
                    agg_counts[k] += v
                for seg in segs:
                    if len(seg) < 2:
                        continue
                    cleaned_sections.append(seg)
                    stats.add_segment(seg)
                    for st in seg:
                        if st.iki_valid:
                            valid_ikis.append(st.iki_ms)

            active_wpm = compute_active_wpm(valid_ikis, spec)
            stats.add_active_wpm(active_wpm)

            for seg in cleaned_sections:
                num_segments += 1
                records = build_segment_records(
                    seg, active_wpm=active_wpm, task_mode="copy", spec=spec, max_len=max_len
                )
                for rec in records:
                    if single_author_smoke:
                        mod = seg_counter % 10
                        split = "val" if mod == 8 else ("test" if mod == 9 else "train")
                        seg_counter += 1
                    else:
                        split = author_split
                    writer.add(split, rec)

            if log_every > 0 and len(participant_splits) % log_every == 0:
                elapsed = time.perf_counter() - t0
                print(
                    f"[aalto-etl] files={files_processed} participants={len(participant_splits)} "
                    f"kept_steps={agg_counts['kept_steps']} elapsed={elapsed:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

            if limit_participants is not None and len(participant_splits) >= limit_participants:
                return False
        return True

    allowed: set[str] | None = load_allowed_aalto_participants(metadata_path) if metadata_path else None
    metadata_filtered = metadata_path is not None
    if allowed is not None and len(allowed) == 0:
        raise ValueError(
            "Aalto metadata matched 0 QWERTY full/laptop participants; verify LAYOUT/KEYBOARD_TYPE columns"
        )

    # 1. Stream loose files if provided.
    stop_early = False
    total_sources = len(file_list)
    zf_ctx: zipfile.ZipFile | None = zipfile.ZipFile(zip_file, "r") if zip_file is not None else None
    try:
        zip_members: list[zipfile.ZipInfo] = []
        if zf_ctx is not None:
            meta_info: zipfile.ZipInfo | None = None
            for info in zf_ctx.infolist():
                if info.is_dir():
                    continue
                posix = PurePosixPath(info.filename)
                if "__MACOSX" in posix.parts or posix.name.startswith("._"):
                    continue
                if posix.name == "metadata_participants.txt" and meta_info is None:
                    meta_info = info
                elif posix.name.endswith("_keystrokes.txt"):
                    zip_members.append(info)
            zip_members.sort(key=lambda item: (PurePosixPath(item.filename).name, item.filename))
            total_sources += len(zip_members)
            if allowed is None and meta_info is not None:
                with zf_ctx.open(meta_info, "r") as raw_meta:
                    with io.TextIOWrapper(raw_meta, encoding="utf-8-sig", errors="replace", newline="") as txt_meta:
                        allowed = load_allowed_aalto_participants_from_stream(txt_meta)
                metadata_filtered = True
                if len(allowed) == 0:
                    raise ValueError(
                        "Aalto metadata matched 0 QWERTY full/laptop participants; verify LAYOUT/KEYBOARD_TYPE columns"
                    )

        for fpath in file_list:
            if limit_participants is not None and len(participant_splits) >= limit_participants:
                stop_early = True
                break
            if _should_skip_aalto_source(fpath.name, allowed):
                agg_counts["skipped_non_qwerty_files"] += 1
                continue
            parsed, f_counts = parse_aalto_file(fpath, spec, allowed_participants=allowed)
            files_processed += 1
            for k, v in f_counts.items():
                agg_counts[k] += v
            keep_going = _process_parsed_batch(parsed, total_sources)
            del parsed
            if not keep_going:
                stop_early = True
                break

        if zf_ctx is not None and not stop_early:
            for info in zip_members:
                if limit_participants is not None and len(participant_splits) >= limit_participants:
                    break
                if _should_skip_aalto_source(info.filename, allowed):
                    agg_counts["skipped_non_qwerty_files"] += 1
                    continue
                with zf_ctx.open(info, "r") as raw_member:
                    with io.TextIOWrapper(
                        raw_member, encoding="utf-8-sig", errors="replace", newline=""
                    ) as txt_member:
                        parsed, f_counts = parse_aalto_stream(txt_member, spec, allowed_participants=allowed)
                files_processed += 1
                for k, v in f_counts.items():
                    agg_counts[k] += v
                keep_going = _process_parsed_batch(parsed, total_sources)
                del parsed
                if not keep_going:
                    break
    finally:
        if zf_ctx is not None:
            zf_ctx.close()

    raw_rows = agg_counts["raw_rows"]
    kept_steps = agg_counts["kept_steps"]
    drop_rate = round(1.0 - (kept_steps / raw_rows), 4) if raw_rows > 0 else 0.0

    report = {
        "dataset": "aalto-136m",
        "files_processed": files_processed,
        "metadata_filtered": metadata_filtered,
        "num_participants": len(participant_splits),
        "num_sessions_sections": num_sessions,
        "num_segments": num_segments,
        "counters": dict(agg_counts),
        "drop_rate_vs_raw_rows": drop_rate,
        "metrics": stats.summary(),
    }
    manifest = writer.finalize(participant_splits=participant_splits, report=report)
    report["splits"] = manifest["splits"]
    (out_path / "report.json").write_text(json_dumps(report), encoding="utf-8")
    return report


def json_dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Aalto 136M shards")
    parser.add_argument("--input-dir", type=Path, help="Directory containing *_keystrokes.txt")
    parser.add_argument("--input-file", type=Path, help="Single keystrokes file (smoke mode)")
    parser.add_argument("--zip-file", type=Path, help="Official Keystrokes.zip to stream directly without extracting")
    parser.add_argument("--metadata", type=Path, help="Optional metadata_participants.txt")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--limit-participants", type=int, default=None, help="Optional max kept participants to process")
    parser.add_argument("--log-every", type=int, default=5000, help="Progress log interval in kept participants")
    parser.add_argument("--smoke-split", action="store_true", help="Allow segment-level split when only 1 author")
    parser.add_argument("--spec", type=Path, default=None)
    args = parser.parse_args()

    files: list[Path] = []
    if args.input_file:
        files.append(args.input_file)
    if args.input_dir:
        files.extend(sorted(args.input_dir.glob("*_keystrokes.txt")))
        if not args.metadata and (args.input_dir / "metadata_participants.txt").exists():
            args.metadata = args.input_dir / "metadata_participants.txt"
    if not files and not args.zip_file:
        raise SystemExit("Provide --zip-file, --input-file, or --input-dir with *_keystrokes.txt files")

    report = run_aalto_etl(
        files=files,
        out_dir=args.out_dir,
        metadata_path=args.metadata,
        max_len=args.max_len,
        smoke_split=args.smoke_split,
        spec_path=args.spec,
        zip_file=args.zip_file,
        limit_participants=args.limit_participants,
        log_every=args.log_every,
    )
    print(json_dumps(report))


if __name__ == "__main__":
    main()
