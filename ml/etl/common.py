"""Common ETL cleaning, segmentation, feature packing, sharding, and reporting utilities."""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ml.features import CompiledSpec, clamp, extract_features


@dataclass
class RawKeyEvent:
    down_ms: float
    up_ms: float
    kind: str  # 'character' | 'enter' | 'backspace'
    character: str | None
    key_code: str
    is_shifted: int
    break_before: bool = False


@dataclass
class CleanedStep:
    kind: str
    character: str | None
    key_code: str
    is_shifted: int
    iki_ms: float
    dwell_ms: float
    iki_valid: bool
    before: str = ""
    after: str = ""


def assign_author_split(
    dataset: str,
    participant_id: str,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> str:
    train_r, val_r, test_r = ratios
    if abs((train_r + val_r + test_r) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")
    digest = hashlib.sha256(f"{dataset}:{participant_id}".encode("utf-8")).hexdigest()
    u = int(digest[:16], 16) / float(1 << 64)
    if u < train_r:
        return "train"
    if u < train_r + val_r:
        return "val"
    return "test"


def compute_active_wpm(valid_ikis: Sequence[float], spec: CompiledSpec) -> float:
    norm = spec.norm
    motor = [float(x) for x in valid_ikis if 20.0 <= x <= 1000.0]
    if not motor:
        return float(norm["wpm_ref"])
    med = float(np.median(np.asarray(motor, dtype=np.float64)))
    if med <= 0.0:
        return float(norm["wpm_ref"])
    return clamp(float(norm["wpm_ms_num"]) / med, float(norm["wpm_min"]), float(norm["wpm_max"]))


def clean_and_segment_events(
    events: Sequence[RawKeyEvent],
) -> tuple[list[list[CleanedStep]], dict[str, int]]:
    """Apply Spec 3.2.3 cleaning rules and split into continuous segments."""
    counts = {
        "input_events": len(events),
        "kept_steps": 0,
        "dropped_neg_time": 0,
        "dropped_zero_dwell": 0,
        "dropped_long_dwell": 0,
        "long_iki_cuts": 0,
        "clamped_zero_iki": 0,
        "external_cuts": 0,
    }

    segments: list[list[CleanedStep]] = []
    cur_seg: list[CleanedStep] = []
    prev_down_ms: float | None = None

    def flush_segment() -> None:
        nonlocal cur_seg, prev_down_ms
        if cur_seg:
            segments.append(cur_seg)
            cur_seg = []
        prev_down_ms = None

    for ev in events:
        if ev.break_before:
            if cur_seg:
                counts["external_cuts"] += 1
            flush_segment()

        dwell = float(ev.up_ms - ev.down_ms)
        iki: float | None = float(ev.down_ms - prev_down_ms) if prev_down_ms is not None else None

        if dwell < 0.0 or (iki is not None and iki < 0.0):
            counts["dropped_neg_time"] += 1
            flush_segment()
            continue

        if dwell == 0.0:
            counts["dropped_zero_dwell"] += 1
            flush_segment()
            continue

        if dwell > 1500.0:
            counts["dropped_long_dwell"] += 1
            flush_segment()
            continue

        iki_valid = iki is not None
        if iki is not None and iki > 15000.0:
            counts["long_iki_cuts"] += 1
            flush_segment()
            iki = None
            iki_valid = False

        if iki is not None and iki == 0.0:
            counts["clamped_zero_iki"] += 1
            iki = 1.0

        step = CleanedStep(
            kind=ev.kind,
            character=ev.character,
            key_code=ev.key_code,
            is_shifted=ev.is_shifted,
            iki_ms=float(iki) if iki is not None else 0.0,
            dwell_ms=dwell,
            iki_valid=iki_valid,
        )
        cur_seg.append(step)
        prev_down_ms = ev.down_ms
        counts["kept_steps"] += 1

    flush_segment()
    return segments, counts


def annotate_segment_text(segment: list[CleanedStep]) -> list[dict[str, Any]]:
    """Reconstruct before/after text inside a continuous segment (no drift)."""
    text = ""
    step_dicts: list[dict[str, Any]] = []
    for st in segment:
        before = text
        if st.kind == "backspace":
            if text:
                text = text[:-1]
            step_dicts.append({
                "kind": "backspace",
                "key_code": st.key_code,
                "is_shifted": 0,
                "iki_ms": st.iki_ms,
                "dwell_ms": st.dwell_ms,
                "before": before,
                "after": text,
            })
        elif st.kind == "enter":
            text += "\n"
            step_dicts.append({
                "kind": "enter",
                "key_code": st.key_code,
                "is_shifted": 0,
                "iki_ms": st.iki_ms,
                "dwell_ms": st.dwell_ms,
                "before": before,
                "after": text,
            })
        else:
            ch = st.character if st.character is not None else ""
            text += ch
            step_dicts.append({
                "kind": "character",
                "character": ch,
                "key_code": st.key_code,
                "is_shifted": st.is_shifted,
                "iki_ms": st.iki_ms,
                "dwell_ms": st.dwell_ms,
                "before": before,
                "after": text,
            })
    return step_dicts


@dataclass
class SequenceRecord:
    cat_ids: np.ndarray  # uint8[L, 12]
    cont_feats: np.ndarray  # float32[L, 28]
    iki_ms: np.ndarray  # float32[L]
    dwell_ms: np.ndarray  # float32[L]
    iki_valid: np.ndarray  # uint8[L]
    task_mode_id: int
    active_wpm: float


def build_segment_records(
    segment: list[CleanedStep],
    active_wpm: float,
    task_mode: str,
    spec: CompiledSpec,
    max_len: int | None = None,
    stride: int | None = None,
) -> list[SequenceRecord]:
    if len(segment) < 2:
        return []

    task_mode_id = spec.task_mode_to_id[task_mode]
    ref_iki = float(spec.norm["wpm_ms_num"]) / clamp(
        active_wpm, float(spec.norm["wpm_min"]), float(spec.norm["wpm_max"])
    )

    iki_arr = np.asarray(
        [st.iki_ms if st.iki_valid else ref_iki for st in segment],
        dtype=np.float32,
    )
    dwell_arr = np.asarray([st.dwell_ms for st in segment], dtype=np.float32)
    iki_valid_arr = np.asarray([1 if st.iki_valid else 0 for st in segment], dtype=np.uint8)

    step_dicts = annotate_segment_text(segment)
    cat_ids, cont_feats = extract_features(
        step_dicts,
        spec=spec,
        task_mode=task_mode,
        target_wpm=active_wpm,
        iki_ms=iki_arr.tolist(),
        dwell_ms=dwell_arr.tolist(),
    )
    cat_u8 = cat_ids.astype(np.uint8)

    n = len(segment)
    if max_len is None or n <= max_len:
        return [
            SequenceRecord(
                cat_ids=cat_u8,
                cont_feats=cont_feats,
                iki_ms=iki_arr,
                dwell_ms=dwell_arr,
                iki_valid=iki_valid_arr,
                task_mode_id=task_mode_id,
                active_wpm=float(active_wpm),
            )
        ]

    step_stride = stride if (stride is not None and stride > 0) else max_len
    records: list[SequenceRecord] = []
    start = 0
    while start < n:
        end = min(start + max_len, n)
        if end - start >= 2:
            records.append(
                SequenceRecord(
                    cat_ids=cat_u8[start:end].copy(),
                    cont_feats=cont_feats[start:end].copy(),
                    iki_ms=iki_arr[start:end].copy(),
                    dwell_ms=dwell_arr[start:end].copy(),
                    iki_valid=iki_valid_arr[start:end].copy(),
                    task_mode_id=task_mode_id,
                    active_wpm=float(active_wpm),
                )
            )
        if end >= n:
            break
        start += step_stride
    return records


class _OnlinePearson:
    """Single-pass numerically stable Welford/Chan online Pearson correlation."""

    def __init__(self) -> None:
        self.n = 0
        self.mean_x = 0.0
        self.mean_y = 0.0
        self.m2_x = 0.0
        self.m2_y = 0.0
        self.c_xy = 0.0

    def add(self, x: float, y: float) -> None:
        self.n += 1
        dx = x - self.mean_x
        dy = y - self.mean_y
        self.mean_x += dx / self.n
        self.mean_y += dy / self.n
        dx2 = x - self.mean_x
        dy2 = y - self.mean_y
        self.m2_x += dx * dx2
        self.m2_y += dy * dy2
        self.c_xy += dx * dy2

    def pearson(self) -> float | None:
        if self.n < 3:
            return None
        std_x = math.sqrt(max(0.0, self.m2_x / self.n))
        std_y = math.sqrt(max(0.0, self.m2_y / self.n))
        if std_x < 1e-12 or std_y < 1e-12:
            return None
        denom = math.sqrt(self.m2_x * self.m2_y)
        if denom <= 0.0:
            return None
        r = max(-1.0, min(1.0, self.c_xy / denom))
        return round(float(r), 4)


class _ReservoirSampler:
    """Bounded-memory deterministic reservoir sampler (exact when count <= max_samples)."""

    def __init__(self, max_samples: int = 200_000, seed: int = 42) -> None:
        if max_samples <= 0:
            raise ValueError(f"max_samples must be > 0, got {max_samples}")
        self.max_samples = int(max_samples)
        self._rng = random.Random(seed)
        self.samples: list[float] = []
        self.count = 0
        self.max_val = float("-inf")
        # Vitter / Li Algorithm L state for O(k (1 + log(N/k))) skipping when N > max_samples.
        self._w = 0.0
        self._next_idx = self.max_samples

    def _init_alg_l(self) -> None:
        k = self.max_samples
        u_w = max(1e-15, self._rng.random())
        self._w = math.exp(math.log(u_w) / k)
        u_s = max(1e-15, self._rng.random())
        denom = math.log1p(-self._w)
        skip = int(math.floor(math.log(u_s) / denom)) if denom < 0.0 else 0
        self._next_idx = k + skip

    def add(self, value: float) -> None:
        val = float(value)
        if val > self.max_val:
            self.max_val = val
        idx = self.count
        self.count += 1
        if idx < self.max_samples:
            self.samples.append(val)
            if self.count == self.max_samples:
                self._init_alg_l()
            return
        if idx == self._next_idx:
            pos = self._rng.randrange(self.max_samples)
            self.samples[pos] = val
            u_w = max(1e-15, self._rng.random())
            self._w *= math.exp(math.log(u_w) / self.max_samples)
            u_s = max(1e-15, self._rng.random())
            denom = math.log1p(-self._w)
            skip = int(math.floor(math.log(u_s) / denom)) if denom < 0.0 else 0
            self._next_idx += skip + 1


class StatsAccumulator:
    """Bounded-memory empirical statistics collector on cleaned segments for Spec Section 0 checks."""

    def __init__(self, max_samples: int = 200_000, seed: int = 42) -> None:
        self.max_samples = int(max_samples)
        self.seed = int(seed)
        self._valid_ikis = _ReservoirSampler(max_samples=self.max_samples, seed=self.seed)
        self._dwells = _ReservoirSampler(max_samples=self.max_samples, seed=self.seed + 1)
        self.rollover_count = 0
        self.rollover_total = 0
        self._same_step_corr = _OnlinePearson()
        self._prev_dwell_corr = _OnlinePearson()
        self._bs_ikis_by_run: dict[int, _ReservoirSampler] = {
            k: _ReservoirSampler(max_samples=self.max_samples, seed=self.seed + 10 + k)
            for k in (1, 2, 3, 4, 5)
        }
        self._active_wpms = _ReservoirSampler(max_samples=self.max_samples, seed=self.seed + 2)

    def add_segment(self, segment: Sequence[CleanedStep]) -> None:
        consec_bs = 0
        for i, st in enumerate(segment):
            self._dwells.add(st.dwell_ms)
            if st.kind == "backspace":
                consec_bs += 1
            else:
                consec_bs = 0

            if st.iki_valid:
                iki_clamped = max(1.0, st.iki_ms)
                dwell_clamped = max(1.0, st.dwell_ms)
                log_iki = math.log(iki_clamped)
                log_dwell = math.log(dwell_clamped)
                self._valid_ikis.add(st.iki_ms)
                self._same_step_corr.add(log_iki, log_dwell)

                if i > 0:
                    prev_dwell = segment[i - 1].dwell_ms
                    self.rollover_total += 1
                    if prev_dwell > st.iki_ms:
                        self.rollover_count += 1
                    self._prev_dwell_corr.add(log_iki, math.log(max(1.0, prev_dwell)))

                if st.kind == "backspace":
                    bucket = min(5, consec_bs)
                    self._bs_ikis_by_run[bucket].add(st.iki_ms)

    def add_active_wpm(self, wpm: float) -> None:
        self._active_wpms.add(float(wpm))

    @staticmethod
    def _quantiles_from_sampler(sampler: _ReservoirSampler) -> dict[str, float]:
        if sampler.count == 0 or not sampler.samples:
            return {"count": 0}
        arr = np.asarray(sampler.samples, dtype=np.float64)
        return {
            "count": int(sampler.count),
            "p10": round(float(np.percentile(arr, 10)), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "p99": round(float(np.percentile(arr, 99)), 2),
            "max": round(float(sampler.max_val), 2),
        }

    def summary(self) -> dict[str, Any]:
        ror = (
            round(self.rollover_count / self.rollover_total, 4)
            if self.rollover_total > 0
            else None
        )
        bs_medians: dict[str, float | None] = {}
        for k in (1, 2, 3, 4, 5):
            label = "5+" if k == 5 else str(k)
            sampler = self._bs_ikis_by_run[k]
            bs_medians[label] = (
                round(float(np.median(np.asarray(sampler.samples, dtype=np.float64))), 2)
                if sampler.count > 0
                else None
            )
        return {
            "iki_quantiles_ms": self._quantiles_from_sampler(self._valid_ikis),
            "dwell_quantiles_ms": self._quantiles_from_sampler(self._dwells),
            "rollover_count": self.rollover_count,
            "rollover_total": self.rollover_total,
            "rollover_rate": ror,
            "corr_log_iki_dwell_same_step": self._same_step_corr.pearson(),
            "corr_log_iki_prev_dwell": self._prev_dwell_corr.pearson(),
            "backspace_run_median_iki_ms": bs_medians,
            "active_wpm_quantiles": self._quantiles_from_sampler(self._active_wpms),
        }


@dataclass
class _SplitBuffer:
    cat_chunks: list[np.ndarray] = field(default_factory=list)
    cont_chunks: list[np.ndarray] = field(default_factory=list)
    iki_chunks: list[np.ndarray] = field(default_factory=list)
    dwell_chunks: list[np.ndarray] = field(default_factory=list)
    valid_chunks: list[np.ndarray] = field(default_factory=list)
    lengths: list[int] = field(default_factory=list)
    task_modes: list[int] = field(default_factory=list)
    active_wpms: list[float] = field(default_factory=list)
    shard_mode_counts: dict[str, int] = field(default_factory=lambda: {"0": 0, "1": 0})
    total_mode_counts: dict[str, int] = field(default_factory=lambda: {"0": 0, "1": 0})
    num_tokens: int = 0
    shard_idx: int = 0
    shard_infos: list[dict[str, Any]] = field(default_factory=list)
    total_seqs: int = 0
    total_tokens: int = 0


class ShardWriter:
    """Streams sequences into compressed/uncompressed NPZ shards + manifest.json."""

    def __init__(
        self,
        out_dir: Path | str,
        dataset_name: str,
        max_tokens_per_shard: int = 500_000,
        compress: bool = False,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_name = dataset_name
        self.max_tokens_per_shard = max_tokens_per_shard
        self.compress = compress
        self.splits: dict[str, _SplitBuffer] = {
            "train": _SplitBuffer(),
            "val": _SplitBuffer(),
            "test": _SplitBuffer(),
        }

    def add(self, split: str, rec: SequenceRecord) -> None:
        if split not in self.splits:
            raise ValueError(f"Unknown split {split}")
        buf = self.splits[split]
        seq_len = int(rec.cat_ids.shape[0])
        mode_key = str(int(rec.task_mode_id))
        buf.cat_chunks.append(rec.cat_ids)
        buf.cont_chunks.append(rec.cont_feats)
        buf.iki_chunks.append(rec.iki_ms)
        buf.dwell_chunks.append(rec.dwell_ms)
        buf.valid_chunks.append(rec.iki_valid)
        buf.lengths.append(seq_len)
        buf.task_modes.append(rec.task_mode_id)
        buf.active_wpms.append(rec.active_wpm)
        buf.shard_mode_counts[mode_key] = buf.shard_mode_counts.get(mode_key, 0) + 1
        buf.total_mode_counts[mode_key] = buf.total_mode_counts.get(mode_key, 0) + 1
        buf.num_tokens += seq_len
        buf.total_seqs += 1
        buf.total_tokens += seq_len
        if buf.num_tokens >= self.max_tokens_per_shard:
            self._flush_split(split)

    def _flush_split(self, split: str) -> None:
        buf = self.splits[split]
        if not buf.lengths:
            return
        shard_name = f"{split}_{buf.shard_idx:04d}.npz"
        shard_path = self.out_dir / shard_name
        offsets = np.zeros(len(buf.lengths) + 1, dtype=np.int64)
        np.cumsum(np.asarray(buf.lengths, dtype=np.int64), out=offsets[1:])

        save_fn = np.savez_compressed if self.compress else np.savez
        save_fn(
            shard_path,
            offsets=offsets,
            cat_ids=np.concatenate(buf.cat_chunks, axis=0),
            cont_feats=np.concatenate(buf.cont_chunks, axis=0),
            iki_ms=np.concatenate(buf.iki_chunks, axis=0),
            dwell_ms=np.concatenate(buf.dwell_chunks, axis=0),
            iki_valid=np.concatenate(buf.valid_chunks, axis=0),
            seq_task_mode=np.asarray(buf.task_modes, dtype=np.uint8),
            seq_active_wpm=np.asarray(buf.active_wpms, dtype=np.float32),
        )
        buf.shard_infos.append(
            {
                "file": shard_name,
                "num_sequences": len(buf.lengths),
                "num_tokens": buf.num_tokens,
                "task_mode_counts": {k: int(v) for k, v in sorted(buf.shard_mode_counts.items())},
            }
        )
        buf.shard_idx += 1
        buf.cat_chunks.clear()
        buf.cont_chunks.clear()
        buf.iki_chunks.clear()
        buf.dwell_chunks.clear()
        buf.valid_chunks.clear()
        buf.lengths.clear()
        buf.task_modes.clear()
        buf.active_wpms.clear()
        buf.shard_mode_counts = {"0": 0, "1": 0}
        buf.num_tokens = 0

    def finalize(
        self,
        participant_splits: dict[str, str],
        report: dict[str, Any],
    ) -> dict[str, Any]:
        for split in list(self.splits.keys()):
            self._flush_split(split)

        manifest = {
            "dataset": self.dataset_name,
            "splits": {
                split: {
                    "num_sequences": buf.total_seqs,
                    "num_tokens": buf.total_tokens,
                    "task_mode_counts": {k: int(v) for k, v in sorted(buf.total_mode_counts.items())},
                    "shards": buf.shard_infos,
                }
                for split, buf in self.splits.items()
            },
        }
        (self.out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        (self.out_dir / "splits.json").write_text(
            json.dumps(participant_splits, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (self.out_dir / "report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return manifest
