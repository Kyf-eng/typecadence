"""KUPA-KEYS zero-shot external blind test ETL builder."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from ml.etl.common import (
    RawKeyEvent,
    ShardWriter,
    StatsAccumulator,
    build_segment_records,
    clean_and_segment_events,
    compute_active_wpm,
)
from ml.features import CompiledSpec, load_model_spec


def load_allowed_kupa_participants(meta_path: Path) -> set[str]:
    allowed: set[str] = set()
    with meta_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            pid = (row.get("id") or "").strip()
            layout = (row.get("layoutnow") or "").strip().upper()
            if pid and layout == "QWERTY":
                allowed.add(pid)
    return allowed


def _iter_kupa_rows_safe(path: Path) -> Iterator[dict[str, str]]:
    """Stream CSV rows safely, stopping gracefully on truncated HTTP range prefix tail lines."""
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        expected_cols = len(reader.fieldnames or [])
        try:
            for row in reader:
                if None in row or (expected_cols and len(row) < expected_cols):
                    break
                if not row.get("id") or not row.get("time") or not row.get("type"):
                    continue
                try:
                    float(row["time"])
                except ValueError:
                    break
                yield row
        except csv.Error:
            return


def _scan_kupa_last_rows(path: Path) -> dict[str, int]:
    """Lightweight streaming scan recording each participant's final valid row index.

    Allows immediate flush-and-free at contiguous participant ID transitions while
    preserving exact key pairing & active_wpm when participant IDs are interleaved.
    """
    last_row_idx: dict[str, int] = {}
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        try:
            header = next(reader, None)
        except csv.Error:
            return last_row_idx
        if not header:
            return last_row_idx
        expected_cols = len(header)
        try:
            id_idx = header.index("id")
            time_idx = header.index("time")
            type_idx = header.index("type")
        except ValueError:
            return last_row_idx

        valid_idx = 0
        try:
            for row in reader:
                if not row:
                    continue
                if len(row) != expected_cols:
                    break
                if not row[id_idx] or not row[time_idx] or not row[type_idx]:
                    continue
                try:
                    float(row[time_idx])
                except ValueError:
                    break
                last_row_idx[row[id_idx].strip()] = valid_idx
                valid_idx += 1
        except csv.Error:
            return last_row_idx
    return last_row_idx


class _KupaParticipantState:
    """Streaming per-participant physical key pairing and repeat reconstruction state."""

    def __init__(self) -> None:
        self.held_downs: dict[str, dict[str, Any]] = {}
        self.repeat_closed: set[str] = set()
        self.completed: list[tuple[int, RawKeyEvent]] = []
        self.seq_counter = 0
        self.pending_break = False
        self.expected_cursor: int | None = None
        self.last_non_mod_down_ms: float | None = None

    def process_row(self, row: dict[str, str], spec: CompiledSpec, counters: dict[str, int]) -> None:
        ev_type = (row.get("type") or "").strip()
        t_ms = float(row["time"])

        if ev_type == "capture" or ev_type in ("input", "insert"):
            return

        if ev_type == "click":
            if self.last_non_mod_down_ms is not None or self.held_downs:
                counters["pointer_cuts"] += 1
                self.pending_break = True
            rs_str = (row.get("range_start") or "").strip()
            re_str = (row.get("range_end") or "").strip()
            if rs_str and re_str and rs_str == re_str:
                try:
                    self.expected_cursor = int(float(rs_str))
                except ValueError:
                    self.expected_cursor = None
            else:
                self.expected_cursor = None
            return

        raw_code = (row.get("key_code") or "").strip()
        key_val = row.get("key") or ""
        is_repeat = (row.get("is_repeat") or "").strip() == "True"

        if ev_type == "up":
            if raw_code in self.repeat_closed:
                self.repeat_closed.discard(raw_code)
                return
            if raw_code in self.held_downs:
                entry = self.held_downs.pop(raw_code)
                self.completed.append(
                    (
                        entry["seq"],
                        RawKeyEvent(
                            down_ms=entry["down_ms"],
                            up_ms=t_ms,
                            kind=entry["kind"],
                            character=entry["character"],
                            key_code=entry["key_code"],
                            is_shifted=entry["is_shifted"],
                            break_before=entry["break_before"],
                        ),
                    )
                )
            return

        if ev_type != "down":
            return

        mapped_code = spec.kupa_alias_to_ansi.get(raw_code, raw_code)

        # 1. Strip pure modifiers (including ShiftLeft repeats) without cutting segment.
        if (
            raw_code in spec.modifier_codes
            or mapped_code in spec.modifier_codes
            or key_val in spec.modifier_codes
        ):
            counters["stripped_modifiers"] += 1
            return

        # 2. Cut segment on Ctrl/Alt/Meta shortcuts.
        if (
            (row.get("ctrl_key") or "").strip() == "True"
            or (row.get("alt_key") or "").strip() == "True"
            or (row.get("meta_key") or "").strip() == "True"
        ):
            counters["shortcut_cuts"] += 1
            self.pending_break = True
            self.expected_cursor = None
            return

        # 3. Map to 50 ANSI typing keys.
        kind = ""
        char: str | None = None
        ansi_code = ""
        is_shifted = 0

        if mapped_code == "Backspace" or key_val == "Backspace":
            kind = "backspace"
            ansi_code = "Backspace"
            is_shifted = 0
        elif mapped_code == "Enter" or key_val == "Enter":
            kind = "enter"
            ansi_code = "Enter"
            is_shifted = 0
        elif mapped_code == "Space" or key_val == " ":
            kind = "character"
            char = " "
            ansi_code = "Space"
            is_shifted = 0
        elif (
            len(key_val) == 1
            and key_val in spec.char_to_physical
            and mapped_code in spec.key_to_id
            and spec.key_to_id[mapped_code] >= 4
        ):
            _, is_shifted = spec.char_to_physical[key_val]
            kind = "character"
            char = key_val
            ansi_code = mapped_code
        else:
            # Navigation keys (ArrowLeft/Right, Delete, Tab, etc.) cut segment.
            counters["nav_or_unmapped_cuts"] += 1
            self.pending_break = True
            self.expected_cursor = None
            return

        # 4. Check cursor continuity & selections.
        rs_str = (row.get("range_start") or "").strip()
        re_str = (row.get("range_end") or "").strip()
        if rs_str and re_str:
            try:
                rs = int(float(rs_str))
                re_ = int(float(re_str))
                if rs != re_:
                    counters["cursor_jump_cuts"] += 1
                    self.pending_break = True
                elif self.expected_cursor is not None and rs != self.expected_cursor:
                    counters["cursor_jump_cuts"] += 1
                    self.pending_break = True
                self.expected_cursor = max(0, rs - 1) if kind == "backspace" else rs + 1
            except ValueError:
                self.expected_cursor = None
        else:
            self.expected_cursor = None

        # 5. Handle Backspace repeat reconstruction vs normal key press.
        if is_repeat:
            if ansi_code == "Backspace":
                if raw_code in self.held_downs:
                    first = self.held_downs.pop(raw_code)
                    first_up = max(first["down_ms"] + 15.0, min(t_ms, first["down_ms"] + 1500.0))
                    self.completed.append(
                        (
                            first["seq"],
                            RawKeyEvent(
                                down_ms=first["down_ms"],
                                up_ms=first_up,
                                kind="backspace",
                                character=None,
                                key_code="Backspace",
                                is_shifted=0,
                                break_before=first["break_before"],
                            ),
                        )
                    )
                    self.repeat_closed.add(raw_code)

                if self.last_non_mod_down_ms is not None:
                    iki_rep = t_ms - self.last_non_mod_down_ms
                    dwell_rep = max(15.0, iki_rep - 6.0)
                else:
                    dwell_rep = 45.0
                self.completed.append(
                    (
                        self.seq_counter,
                        RawKeyEvent(
                            down_ms=t_ms,
                            up_ms=t_ms + dwell_rep,
                            kind="backspace",
                            character=None,
                            key_code="Backspace",
                            is_shifted=0,
                            break_before=self.pending_break,
                        ),
                    )
                )
                self.seq_counter += 1
                counters["reconstructed_bs_repeats"] += 1
                self.pending_break = False
                self.last_non_mod_down_ms = t_ms
            else:
                self.pending_break = True
            return

        if raw_code in self.held_downs:
            self.held_downs.pop(raw_code)
            self.pending_break = True
        self.repeat_closed.discard(raw_code)

        self.held_downs[raw_code] = {
            "seq": self.seq_counter,
            "down_ms": t_ms,
            "kind": kind,
            "character": char,
            "key_code": ansi_code,
            "is_shifted": is_shifted,
            "break_before": self.pending_break,
        }
        self.seq_counter += 1
        self.pending_break = False
        self.last_non_mod_down_ms = t_ms

    def finalize(self, counters: dict[str, int]) -> list[RawKeyEvent]:
        counters["unmatched_eof_downs"] += len(self.held_downs)
        self.held_downs.clear()
        self.completed.sort(key=lambda pair: pair[0])
        return [ev for _seq, ev in self.completed]


def _empty_kupa_counters() -> dict[str, int]:
    return {
        "raw_rows": 0,
        "filtered_non_qwerty_rows": 0,
        "stripped_modifiers": 0,
        "shortcut_cuts": 0,
        "pointer_cuts": 0,
        "cursor_jump_cuts": 0,
        "nav_or_unmapped_cuts": 0,
        "reconstructed_bs_repeats": 0,
        "unmatched_eof_downs": 0,
    }


def iter_kupa_participants(
    path: Path,
    spec: CompiledSpec,
    allowed_participants: set[str] | None = None,
    counters_out: dict[str, int] | None = None,
) -> Iterator[tuple[str, list[RawKeyEvent]]]:
    """Stream KUPA participant event lists, releasing each participant immediately after its final row."""
    counters = counters_out if counters_out is not None else _empty_kupa_counters()
    last_row_idx = _scan_kupa_last_rows(path)
    states: dict[str, _KupaParticipantState] = {}

    for valid_idx, row in enumerate(_iter_kupa_rows_safe(path)):
        counters["raw_rows"] += 1
        pid = row["id"].strip()
        if allowed_participants is not None and pid not in allowed_participants:
            counters["filtered_non_qwerty_rows"] += 1
        else:
            st = states.get(pid)
            if st is None:
                st = _KupaParticipantState()
                states[pid] = st
            st.process_row(row, spec, counters)

        if valid_idx == last_row_idx.get(pid):
            st = states.pop(pid, None)
            if st is not None:
                yield pid, st.finalize(counters)

    for pid in list(states.keys()):
        st = states.pop(pid)
        yield pid, st.finalize(counters)


def parse_kupa_file(
    path: Path,
    spec: CompiledSpec,
    allowed_participants: set[str] | None = None,
) -> tuple[dict[str, list[RawKeyEvent]], dict[str, int]]:
    counters = _empty_kupa_counters()
    events_by_pid: dict[str, list[RawKeyEvent]] = {}
    for pid, events in iter_kupa_participants(
        path, spec, allowed_participants=allowed_participants, counters_out=counters
    ):
        events_by_pid[pid] = events
    return events_by_pid, counters


def run_kupa_etl(
    task1_files: list[Path],
    task2_files: list[Path],
    out_dir: Path,
    meta_file: Path | None = None,
    max_len: int | None = None,
    stride: int | None = None,
    spec_path: Path | None = None,
    log_every: int = 200,
) -> dict[str, Any]:
    spec = load_model_spec(spec_path)
    allowed = load_allowed_kupa_participants(meta_file) if meta_file else None
    writer = ShardWriter(out_dir=out_dir, dataset_name="kupa-keys")
    stats_task1 = StatsAccumulator()
    stats_task2 = StatsAccumulator()
    stats_all = StatsAccumulator()

    participant_splits: dict[str, str] = {}
    agg_counts: dict[str, int] = defaultdict(int)
    num_sessions = 0
    num_segments = 0
    t0 = time.perf_counter()

    task_specs = [
        ("copy", task1_files, stats_task1),
        ("compose", task2_files, stats_task2),
    ]

    for task_mode, files, mode_stats in task_specs:
        for fpath in files:
            p_counts = _empty_kupa_counters()
            for pid, raw_events in iter_kupa_participants(
                fpath, spec, allowed_participants=allowed, counters_out=p_counts
            ):
                participant_splits[pid] = "test"  # Strictly zero-shot blind test
                num_sessions += 1
                segs, c_counts = clean_and_segment_events(raw_events)
                del raw_events
                for k, v in c_counts.items():
                    agg_counts[k] += v

                valid_segs = [seg for seg in segs if len(seg) >= 2]
                del segs
                valid_ikis = [st.iki_ms for seg in valid_segs for st in seg if st.iki_valid]
                active_wpm = compute_active_wpm(valid_ikis, spec)
                del valid_ikis
                mode_stats.add_active_wpm(active_wpm)
                stats_all.add_active_wpm(active_wpm)

                for seg in valid_segs:
                    num_segments += 1
                    mode_stats.add_segment(seg)
                    stats_all.add_segment(seg)
                    records = build_segment_records(
                        seg,
                        active_wpm=active_wpm,
                        task_mode=task_mode,
                        spec=spec,
                        max_len=max_len,
                        stride=stride,
                    )
                    for rec in records:
                        writer.add("test", rec)
                del valid_segs

                if log_every > 0 and num_sessions % log_every == 0:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[kupa-etl] sessions={num_sessions} participants={len(participant_splits)} "
                        f"kept_steps={agg_counts['kept_steps']} elapsed={elapsed:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )

            for k, v in p_counts.items():
                agg_counts[k] += v

    raw_rows = agg_counts["raw_rows"]
    kept_steps = agg_counts["kept_steps"]
    drop_rate = round(1.0 - (kept_steps / raw_rows), 4) if raw_rows > 0 else 0.0

    report = {
        "dataset": "kupa-keys",
        "meta_filtered": meta_file is not None,
        "num_participants": len(participant_splits),
        "num_sessions": num_sessions,
        "num_segments": num_segments,
        "counters": dict(agg_counts),
        "drop_rate_vs_raw_rows": drop_rate,
        "metrics_all": stats_all.summary(),
        "metrics_task1_copy": stats_task1.summary(),
        "metrics_task2_compose": stats_task2.summary(),
    }
    manifest = writer.finalize(participant_splits=participant_splits, report=report)
    report["splits"] = manifest["splits"]
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build KUPA-KEYS blind test shards")
    parser.add_argument("--task1-file", type=Path, action="append", default=[])
    parser.add_argument("--task2-file", type=Path, action="append", default=[])
    parser.add_argument("--meta-file", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--spec", type=Path, default=None)
    args = parser.parse_args()

    if not args.task1_file and not args.task2_file:
        raise SystemExit("Provide --task1-file and/or --task2-file")

    report = run_kupa_etl(
        task1_files=args.task1_file,
        task2_files=args.task2_file,
        out_dir=args.out_dir,
        meta_file=args.meta_file,
        max_len=args.max_len,
        stride=args.stride,
        spec_path=args.spec,
        log_every=args.log_every,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
