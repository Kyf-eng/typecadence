"""Two-stage training pipeline for RhythmGPT-1M (Stage 1: Aalto pretrain; Stage 2: 70/15/15 compose fine-tune)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections import OrderedDict
from functools import partial
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, IterableDataset

from ml.features import load_model_spec
from ml.loss import bivariate_lognormal_mdn_loss
from ml.model import RhythmGPT1M
from ml.sampler import sample_mdn_batch_torch


def _atomic_write_text(text: str, target_path: Path, mirror_dir: Path | None = None) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    if mirror_dir is not None:
        _atomic_mirror_file(target_path, mirror_dir / target_path.name)


def _atomic_torch_save(payload: dict[str, Any], target_path: Path, mirror_dir: Path | None = None) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp_path, "wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    if mirror_dir is not None:
        _atomic_mirror_file(target_path, mirror_dir / target_path.name)


def _atomic_mirror_file(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")
    try:
        with open(src_path, "rb") as src_fh, open(tmp_dst, "wb") as dst_fh:
            shutil.copyfileobj(src_fh, dst_fh, length=4 * 1024 * 1024)
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
        os.replace(tmp_dst, dst_path)
    finally:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)


def _scan_manifest_shards(
    data_dir: Path,
    split: str,
    task_mode_filter: int | None,
) -> list[tuple[Path, int]]:
    manifest_path = data_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in {data_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_info = manifest["splits"].get(split, {"shards": []})

    shards: list[tuple[Path, int]] = []
    for entry in split_info.get("shards", []):
        spath = data_dir / entry["file"]
        mode_counts = entry.get("task_mode_counts")
        if task_mode_filter is not None and isinstance(mode_counts, dict):
            cnt = int(mode_counts.get(str(task_mode_filter), 0))
            if cnt > 0:
                shards.append((spath, cnt))
            continue
        if task_mode_filter is None and "num_sequences" in entry:
            cnt = int(entry["num_sequences"])
            if cnt > 0:
                shards.append((spath, cnt))
            continue

        # Fallback for older manifests lacking task_mode_counts.
        with np.load(spath) as data:
            seq_modes = data["seq_task_mode"]
            if task_mode_filter is None:
                cnt = int(seq_modes.shape[0])
            else:
                cnt = int(np.sum(seq_modes == task_mode_filter))
        if cnt > 0:
            shards.append((spath, cnt))
    return shards


class ShardSequenceDataset(Dataset):
    """Memory-efficient indexed dataset over ETL .npz shards (used by offline evaluation)."""

    def __init__(
        self,
        data_dir: Path | str,
        split: str = "train",
        task_mode_filter: int | None = None,
        seq_len: int = 256,
        max_cached_shards: int = 8,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.seq_len = seq_len
        self.max_cached_shards = max_cached_shards
        self._cache: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()

        manifest_shards = _scan_manifest_shards(self.data_dir, split, task_mode_filter)
        self.shard_paths: list[Path] = [spath for spath, _ in manifest_shards]
        self.index: list[tuple[int, int]] = []  # (shard_idx, seq_idx_in_shard)

        for shard_idx, spath in enumerate(self.shard_paths):
            with np.load(spath) as data:
                seq_modes = data["seq_task_mode"]
                num_seqs = int(seq_modes.shape[0])
                for s_i in range(num_seqs):
                    if task_mode_filter is None or int(seq_modes[s_i]) == task_mode_filter:
                        self.index.append((shard_idx, s_i))

    def __len__(self) -> int:
        return len(self.index)

    def _load_shard(self, shard_idx: int) -> dict[str, np.ndarray]:
        if shard_idx in self._cache:
            self._cache.move_to_end(shard_idx)
            return self._cache[shard_idx]
        with np.load(self.shard_paths[shard_idx]) as data:
            loaded = {k: data[k] for k in data.files}
        self._cache[shard_idx] = loaded
        if len(self._cache) > self.max_cached_shards:
            self._cache.popitem(last=False)
        return loaded

    def __getitem__(self, idx: int) -> dict[str, np.ndarray | int | float]:
        shard_idx, s_i = self.index[idx]
        shard = self._load_shard(shard_idx)
        offsets = shard["offsets"]
        start = int(offsets[s_i])
        end = int(offsets[s_i + 1])
        if end - start > self.seq_len:
            end = start + self.seq_len
        return {
            "cat_ids": shard["cat_ids"][start:end],
            "cont_feats": shard["cont_feats"][start:end],
            "iki_ms": shard["iki_ms"][start:end],
            "dwell_ms": shard["dwell_ms"][start:end],
            "iki_valid": shard["iki_valid"][start:end],
            "task_mode": int(shard["seq_task_mode"][s_i]),
            "active_wpm": float(shard["seq_active_wpm"][s_i]),
        }


class ShardStreamingDataset(IterableDataset):
    """Shard-aware streaming IterableDataset holding at most 1-2 active shards in RAM.

    Shuffles shard order and intra-shard sequence order per epoch to eliminate random
    cross-shard .npz decompression thrashing on 100M+ token datasets.
    """

    def __init__(
        self,
        data_dir: Path | str,
        split: str = "train",
        task_mode_filter: int | None = None,
        seq_len: int = 256,
        shuffle: bool = True,
        seed: int = 42,
        max_active_shards: int = 2,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.split = split
        self.task_mode_filter = task_mode_filter
        self.seq_len = seq_len
        self.shuffle = shuffle
        self.seed = int(seed)
        self.max_active_shards = max(1, min(2, int(max_active_shards)))
        self._epoch = 0

        shard_entries = _scan_manifest_shards(self.data_dir, split, task_mode_filter)
        self.shards: list[Path] = [spath for spath, _ in shard_entries]
        self.shard_counts: list[int] = [cnt for _, cnt in shard_entries]
        self.total_sequences = sum(self.shard_counts)

    def __len__(self) -> int:
        return self.total_sequences

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _load_active_shard(
        self,
        active_cache: OrderedDict[Path, dict[str, np.ndarray]],
        spath: Path,
    ) -> dict[str, np.ndarray]:
        if spath in active_cache:
            active_cache.move_to_end(spath)
            return active_cache[spath]
        with np.load(spath) as data:
            loaded = {k: data[k] for k in data.files}
        active_cache[spath] = loaded
        while len(active_cache) > self.max_active_shards:
            active_cache.popitem(last=False)
        return loaded

    def __iter__(self) -> Iterator[dict[str, np.ndarray | int | float]]:
        if not self.shards:
            return

        epoch_rng = random.Random(self.seed + self._epoch)
        shard_order = list(self.shards)
        if self.shuffle:
            epoch_rng.shuffle(shard_order)

        worker_info = torch.utils.data.get_worker_info()
        shard_level_partition = False
        if worker_info is None or worker_info.num_workers <= 1:
            assigned_shards = shard_order
            worker_id = 0
            num_workers = 1
        elif len(shard_order) >= worker_info.num_workers:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            assigned_shards = shard_order[worker_id::num_workers]
            shard_level_partition = True
        else:
            # Fewer shards than workers: partition sequences within each shard deterministically.
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            assigned_shards = shard_order

        active_cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()
        try:
            for spath in assigned_shards:
                shard = self._load_active_shard(active_cache, spath)
                seq_modes = shard["seq_task_mode"]
                if self.task_mode_filter is None:
                    indices = list(range(int(seq_modes.shape[0])))
                else:
                    indices = np.flatnonzero(seq_modes == self.task_mode_filter).tolist()
                if not indices:
                    continue

                if self.shuffle:
                    epoch_rng.shuffle(indices)

                if not shard_level_partition and num_workers > 1:
                    indices = indices[worker_id::num_workers]

                offsets = shard["offsets"]
                cat_all = shard["cat_ids"]
                cont_all = shard["cont_feats"]
                iki_all = shard["iki_ms"]
                dwell_all = shard["dwell_ms"]
                valid_all = shard["iki_valid"]
                wpm_all = shard["seq_active_wpm"]

                for s_i in indices:
                    start = int(offsets[s_i])
                    end = int(offsets[s_i + 1])
                    if end - start > self.seq_len:
                        end = start + self.seq_len
                    yield {
                        "cat_ids": cat_all[start:end],
                        "cont_feats": cont_all[start:end],
                        "iki_ms": iki_all[start:end],
                        "dwell_ms": dwell_all[start:end],
                        "iki_valid": valid_all[start:end],
                        "task_mode": int(seq_modes[s_i]),
                        "active_wpm": float(wpm_all[s_i]),
                    }
        finally:
            active_cache.clear()


def collate_sequences(batch: list[dict[str, Any]], max_seq_len: int | None = None) -> dict[str, torch.Tensor]:
    bsz = len(batch)
    lengths = [int(item["cat_ids"].shape[0]) for item in batch]
    seq_len = max(lengths)
    if max_seq_len is not None:
        seq_len = min(seq_len, max_seq_len)

    cat_ids = torch.zeros((bsz, seq_len, 12), dtype=torch.long)
    cont_feats = torch.zeros((bsz, seq_len, 28), dtype=torch.float32)
    iki_ms = torch.ones((bsz, seq_len), dtype=torch.float32)
    dwell_ms = torch.ones((bsz, seq_len), dtype=torch.float32)
    valid_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    iki_valid_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    active_wpm = torch.zeros((bsz,), dtype=torch.float32)
    task_mode = torch.zeros((bsz,), dtype=torch.long)

    for b, item in enumerate(batch):
        length = min(seq_len, int(item["cat_ids"].shape[0]))
        cat_ids[b, :length] = torch.from_numpy(item["cat_ids"][:length].astype(np.int64))
        cont_feats[b, :length] = torch.from_numpy(item["cont_feats"][:length].astype(np.float32))
        iki_ms[b, :length] = torch.from_numpy(item["iki_ms"][:length].astype(np.float32))
        dwell_ms[b, :length] = torch.from_numpy(item["dwell_ms"][:length].astype(np.float32))
        valid_mask[b, :length] = True
        iki_valid_mask[b, :length] = torch.from_numpy(item["iki_valid"][:length] != 0)
        active_wpm[b] = float(item["active_wpm"])
        task_mode[b] = int(item["task_mode"])

    return {
        "cat_ids": cat_ids,
        "cont_feats": cont_feats,
        "iki_ms": iki_ms,
        "dwell_ms": dwell_ms,
        "valid_mask": valid_mask,
        "iki_valid_mask": iki_valid_mask,
        "active_wpm": active_wpm,
        "task_mode": task_mode,
    }


class _EpochStreamRunner:
    """Reproducible epoch-cycling DataLoader wrapper with exact (epoch, batches_in_epoch) resume."""

    def __init__(
        self,
        dataset: ShardStreamingDataset,
        batch_size: int,
        drop_last: bool,
        num_workers: int,
        pin_memory: bool,
        seq_len: int,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.seq_len = seq_len
        self.epoch = 0
        self.batches_in_epoch = 0
        self._iter: Iterator[dict[str, torch.Tensor]] | None = None

    def _start_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self.batches_in_epoch = 0
        self.dataset.set_epoch(self.epoch)
        loader = DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=self.drop_last,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=partial(collate_sequences, max_seq_len=self.seq_len),
        )
        self._iter = iter(loader)

    def next_batch(self) -> dict[str, torch.Tensor]:
        if self._iter is None:
            self._start_epoch(self.epoch)
        assert self._iter is not None
        try:
            batch = next(self._iter)
            self.batches_in_epoch += 1
            return batch
        except StopIteration:
            self._start_epoch(self.epoch + 1)
            assert self._iter is not None
            try:
                batch = next(self._iter)
                self.batches_in_epoch += 1
                return batch
            except StopIteration as exc:
                raise RuntimeError(
                    f"Streaming dataset {self.dataset.data_dir} ({self.dataset.split}) yielded 0 batches"
                ) from exc

    def state_dict(self) -> dict[str, int]:
        return {"epoch": self.epoch, "batches_in_epoch": self.batches_in_epoch}

    def restore(self, state: dict[str, int]) -> None:
        target_epoch = int(state.get("epoch", 0))
        skip_batches = int(state.get("batches_in_epoch", 0))
        self._start_epoch(target_epoch)
        for _ in range(skip_batches):
            self.next_batch()


def _recompute_ema_and_apply_history_dropout(
    cont: torch.Tensor,
    valid_mask: torch.Tensor,
    ema_0: torch.Tensor,
    history_drop_p: float = 0.15,
) -> torch.Tensor:
    """Recompute col 27 (ema_log_iki) sequentially from col 24 and drop cols 24..26 at rate p."""
    bsz, seq_len, _ = cont.shape
    out = cont.clone()
    is_start = out[:, :, 23] >= 0.5

    # Ensure sequence start steps never carry history.
    out[:, :, 24:27] = torch.where(is_start.unsqueeze(-1), torch.zeros_like(out[:, :, 24:27]), out[:, :, 24:27])

    # Recompute EMA recurrently along L (L<=256, ~0.2ms on GPU/CPU).
    ema = ema_0.clone()
    ema_list = []
    for t in range(seq_len):
        ema_t_new = 0.85 * ema + 0.15 * out[:, t, 24]
        ema = torch.where(is_start[:, t], ema_0, ema_t_new)
        ema_list.append(ema)
    out[:, :, 27] = torch.stack(ema_list, dim=1)

    if history_drop_p > 0.0:
        drop = (torch.rand((bsz, seq_len), device=out.device) < history_drop_p) & valid_mask
        out[:, :, 24:27] = torch.where(drop.unsqueeze(-1), torch.zeros_like(out[:, :, 24:27]), out[:, :, 24:27])

    return out


def apply_training_augmentations(
    cont_feats: torch.Tensor,
    valid_mask: torch.Tensor,
    active_wpm: torch.Tensor,
    wpm_jitter_std: float = 0.05,
    wpm_drop_prob: float = 0.10,
    iki_noise_std: float = 0.12,
    dwell_noise_std: float = 0.08,
    history_drop_p: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Spec 2.3 & 4.2 WPM jitter/drop + history noise + history dropout."""
    bsz, seq_len, _ = cont_feats.shape
    device = cont_feats.device
    out = cont_feats.clone()

    # 1. Active WPM log-jitter + 10% conditioning dropout.
    jitter = torch.randn((bsz,), device=device) * wpm_jitter_std
    wpm_aug = (active_wpm * torch.exp(jitter)).clamp(20.0, 180.0)
    drop_cond = torch.rand((bsz,), device=device) < wpm_drop_prob
    wpm_eff = torch.where(drop_cond, torch.full_like(wpm_aug, 60.0), wpm_aug)

    target_log_wpm = torch.log(wpm_eff / 60.0)
    out[:, :, 22] = target_log_wpm.unsqueeze(1).expand(bsz, seq_len) * valid_mask.float()
    ema_0 = torch.log(12000.0 / wpm_eff) - 5.0

    # 2. History noise on non-seq-start valid tokens.
    non_start = valid_mask & (out[:, :, 23] < 0.5)
    if iki_noise_std > 0.0:
        out[:, :, 24] = out[:, :, 24] + torch.randn((bsz, seq_len), device=device) * iki_noise_std * non_start.float()
    if dwell_noise_std > 0.0:
        out[:, :, 25] = out[:, :, 25] + torch.randn((bsz, seq_len), device=device) * dwell_noise_std * non_start.float()

    out = _recompute_ema_and_apply_history_dropout(out, valid_mask, ema_0, history_drop_p=history_drop_p)
    return out, ema_0


@torch.no_grad()
def apply_two_pass_self_conditioning(
    model: RhythmGPT1M,
    cat_ids: torch.Tensor,
    cont_noisy: torch.Tensor,
    valid_mask: torch.Tensor,
    ema_0: torch.Tensor,
    p_ss: float,
    history_drop_p: float = 0.15,
    use_bf16: bool = False,
) -> torch.Tensor:
    """Two-pass parallel self-conditioning (Spec 2.3.2): mix Pass-1 sampled history into cont_feats."""
    if p_ss <= 0.0:
        return cont_noisy

    was_training = model.training
    model.eval()
    with torch.amp.autocast(device_type=cat_ids.device.type, dtype=torch.bfloat16, enabled=use_bf16):
        mdn_p1 = model.forward_train(cat_ids, cont_noisy)
    if was_training:
        model.train()

    iki_hat, dwell_hat = sample_mdn_batch_torch(mdn_p1)  # [B, L]
    bsz, seq_len, _ = cont_noisy.shape
    device = cont_noisy.device
    out = cont_noisy.clone()

    if seq_len <= 1:
        return out

    hat_prev_log_iki = torch.log(iki_hat[:, :-1].clamp(1.0, 30000.0)) - 5.0
    hat_prev_log_dwell = (torch.log(dwell_hat[:, :-1].clamp(1.0, 2000.0)) - 4.6) / 0.5
    hat_rollover = torch.zeros((bsz, seq_len - 1), device=device, dtype=torch.float32)
    if seq_len >= 3:
        hat_rollover[:, 1:] = (dwell_hat[:, :-2] > iki_hat[:, 1:-1]).float()

    replace_mask = (torch.rand((bsz, seq_len - 1), device=device) < p_ss) & valid_mask[:, 1:] & (out[:, 1:, 23] < 0.5)
    out[:, 1:, 24] = torch.where(replace_mask, hat_prev_log_iki, out[:, 1:, 24])
    out[:, 1:, 25] = torch.where(replace_mask, hat_prev_log_dwell, out[:, 1:, 25])
    out[:, 1:, 26] = torch.where(replace_mask, hat_rollover, out[:, 1:, 26])

    return _recompute_ema_and_apply_history_dropout(out, valid_mask, ema_0, history_drop_p=history_drop_p)


def build_stage2_param_groups(model: RhythmGPT1M, backbone_lr: float, head_lr: float, weight_decay: float):
    head_params = []
    backbone_params = []
    head_prefixes = (
        "e_task.",
        "cond_fc1.",
        "cond_fc2.",
        "final_norm.",
        "final_ada_ln.",
        "mdn_fc1.",
        "mdn_fc2.",
    )
    for name, p in model.named_parameters():
        is_head = name.startswith(head_prefixes) or ".ada_ln." in name
        if is_head:
            head_params.append((name, p))
        else:
            backbone_params.append((name, p))

    groups = []
    for lr, named_list in ((backbone_lr, backbone_params), (head_lr, head_params)):
        decay = [p for n, p in named_list if p.ndim >= 2 and not n.endswith(".bias")]
        no_decay = [p for n, p in named_list if p.ndim < 2 or n.endswith(".bias")]
        if decay:
            groups.append({"params": decay, "lr": lr, "base_lr": lr, "weight_decay": weight_decay})
        if no_decay:
            groups.append({"params": no_decay, "lr": lr, "base_lr": lr, "weight_decay": 0.0})
    return groups


def set_key_embeddings_frozen(model: RhythmGPT1M, frozen: bool) -> None:
    for emb in (model.e_key, model.e_hand, model.e_finger):
        for p in emb.parameters():
            p.requires_grad = not frozen


@torch.no_grad()
def evaluate_loader(
    model: RhythmGPT1M,
    loader: DataLoader | None,
    device: torch.device,
    use_bf16: bool,
    max_batches: int | None = None,
    non_blocking: bool = False,
) -> dict[str, float]:
    if loader is None or len(loader) == 0:
        return {}
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_iki = 0.0
    total_dwell = 0.0
    total_tokens = 0.0
    total_iki_tokens = 0.0

    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        cat_ids = batch["cat_ids"].to(device, non_blocking=non_blocking)
        cont_feats = batch["cont_feats"].to(device, non_blocking=non_blocking)
        iki_ms = batch["iki_ms"].to(device, non_blocking=non_blocking)
        dwell_ms = batch["dwell_ms"].to(device, non_blocking=non_blocking)
        valid_mask = batch["valid_mask"].to(device, non_blocking=non_blocking)
        iki_valid_mask = batch["iki_valid_mask"].to(device, non_blocking=non_blocking)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            mdn = model.forward_train(cat_ids, cont_feats)
        loss_dict = bivariate_lognormal_mdn_loss(
            mdn, iki_ms, dwell_ms, valid_mask, iki_valid_mask, dequantize=False, lambda_ent=0.0
        )
        n_tok = float(valid_mask.sum().item())
        n_iki = float((valid_mask & iki_valid_mask).sum().item())
        total_nll += float(loss_dict["nll"].item()) * n_tok
        total_dwell += float(loss_dict["nll_dwell"].item()) * n_tok
        total_iki += float(loss_dict["nll_iki"].item()) * n_iki
        total_tokens += n_tok
        total_iki_tokens += n_iki

    if was_training:
        model.train()
    return {
        "val_nll": total_nll / max(1.0, total_tokens),
        "val_nll_iki": total_iki / max(1.0, total_iki_tokens),
        "val_nll_dwell": total_dwell / max(1.0, total_tokens),
    }


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if total_steps <= warmup_steps:
        return 1.0
    progress = min(1.0, float(step - warmup_steps) / float(total_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def resolve_gpu_preset(preset_arg: str, device: torch.device) -> str:
    """Resolve GPU preset for supported BF16+TF32 GPUs (A100, H100, L4) or CPU."""
    norm = (preset_arg or "auto").lower()
    if norm in {"a100", "h100", "l4"}:
        return norm
    if norm != "auto":
        raise ValueError(f"Unsupported gpu_preset: {preset_arg}")
    if device.type != "cuda":
        return "cpu"

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    name = torch.cuda.get_device_name(dev_idx).lower()
    if "h100" in name:
        return "h100"
    if "a100" in name:
        return "a100"
    if "l4" in name and "l40" not in name:
        return "l4"
    total_vram = torch.cuda.get_device_properties(dev_idx).total_memory
    if total_vram < 32 * (1024**3):
        return "l4"
    return "a100"


def resolve_batch_config(
    stage: int,
    preset: str,
    batch_size: int | None,
    grad_accum_steps: int | None,
) -> tuple[int, int]:
    """Resolve (micro_batch_size, grad_accum_steps) keeping Stage 1=512 and Stage 2=128 effective batch."""
    target_effective = 512 if stage == 1 else 128
    if preset == "l4":
        default_micro, default_accum = (128, 4) if stage == 1 else (64, 2)
    else:
        # a100, h100, or cpu defaults
        default_micro, default_accum = (target_effective, 1)

    if batch_size is None and grad_accum_steps is None:
        return default_micro, default_accum
    if batch_size is not None and grad_accum_steps is not None:
        return max(1, int(batch_size)), max(1, int(grad_accum_steps))
    if batch_size is not None:
        return max(1, int(batch_size)), 1
    accum = max(1, int(grad_accum_steps))  # type: ignore[arg-type]
    return max(1, target_effective // accum), accum


def _capture_rng_state(mix_rng: random.Random) -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "mix_rng": mix_rng.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(rng_state: dict[str, Any], mix_rng: random.Random, device: torch.device) -> None:
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "mix_rng" in rng_state:
        mix_rng.setstate(rng_state["mix_rng"])
    if "numpy" in rng_state:
        np.random.set_state(rng_state["numpy"])
    if "torch_cpu" in rng_state:
        cpu_state = rng_state["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu())
    cuda_states = rng_state.get("torch_cuda")
    if cuda_states is not None and device.type == "cuda" and torch.cuda.is_available():
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() if isinstance(s, torch.Tensor) else s for s in cuda_states])


def _find_resume_checkpoint(
    out_dir: Path,
    mirror_dir: Path | None,
    resume_arg: Path | str | None,
    auto_resume: bool,
) -> Path | None:
    if resume_arg is not None:
        p = Path(resume_arg)
        if not p.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {p}")
        return p
    if not auto_resume:
        return None
    for candidate_dir in [out_dir, *([mirror_dir] if mirror_dir is not None else [])]:
        for name in ("latest.pt", "last.pt"):
            p = candidate_dir / name
            if p.exists():
                return p
    return None


def train(args: argparse.Namespace) -> dict[str, Any]:
    seed = int(getattr(args, "seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    spec = load_model_spec(getattr(args, "spec", None))
    device = resolve_device(getattr(args, "device", "auto"))

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    precision = getattr(args, "precision", "bf16")
    use_bf16 = precision == "bf16" and device.type == "cuda"

    gpu_preset = resolve_gpu_preset(getattr(args, "gpu_preset", "auto"), device)
    micro_batch_req, grad_accum_steps = resolve_batch_config(
        stage=int(args.stage),
        preset=gpu_preset,
        batch_size=getattr(args, "batch_size", None),
        grad_accum_steps=getattr(args, "grad_accum_steps", None),
    )

    num_workers_arg = getattr(args, "num_workers", None)
    num_workers = int(num_workers_arg) if num_workers_arg is not None else (4 if device.type == "cuda" else 0)
    pin_memory_arg = getattr(args, "pin_memory", None)
    pin_memory = bool(pin_memory_arg) if pin_memory_arg is not None else (device.type == "cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mirror_arg = getattr(args, "ckpt_mirror_dir", None)
    mirror_dir = Path(mirror_arg) if mirror_arg is not None else None

    resume_path = _find_resume_checkpoint(
        out_dir=out_dir,
        mirror_dir=mirror_dir,
        resume_arg=getattr(args, "resume", None),
        auto_resume=bool(getattr(args, "auto_resume", False)),
    )

    dropout_arg = getattr(args, "dropout", None)
    dropout = float(dropout_arg) if dropout_arg is not None else (0.10 if args.stage == 1 else 0.15)
    base_model = RhythmGPT1M(spec=spec, dropout=dropout).to(device)

    if args.stage == 2 and resume_path is None:
        init_ckpt = getattr(args, "init_ckpt", None)
        if not init_ckpt:
            raise ValueError("Stage 2 requires --init-ckpt when not resuming")
        ckpt = torch.load(init_ckpt, map_location=device, weights_only=False)
        base_model.load_state_dict(ckpt["model_state_dict"])
        base_model.set_dropout(dropout)

    train_forward_fn = base_model.forward_train
    if bool(getattr(args, "compile", False)) and device.type == "cuda":
        train_forward_fn = torch.compile(base_model.forward_train, dynamic=True)

    # Build shard-streaming datasets & DataLoaders
    seq_len_arg = getattr(args, "seq_len", None)
    seq_len = int(seq_len_arg) if seq_len_arg is not None else (128 if args.stage == 1 else 256)

    stream_runners: dict[str, _EpochStreamRunner] = {}
    stream_weights_map: dict[str, float] = {}

    if args.stage == 1:
        aalto_dir = getattr(args, "aalto_dir", None)
        if not aalto_dir:
            raise ValueError("Stage 1 requires --aalto-dir")
        train_ds = ShardStreamingDataset(aalto_dir, split="train", seq_len=seq_len, shuffle=True, seed=seed)
        val_ds = ShardStreamingDataset(aalto_dir, split="val", seq_len=seq_len, shuffle=False, seed=seed)
        if len(train_ds) == 0:
            raise RuntimeError(f"Stage 1 found zero training sequences in {aalto_dir}")
        dl_batch = min(micro_batch_req, max(1, len(train_ds)))
        dl_workers = min(num_workers, len(train_ds.shards)) if num_workers > 0 else 0
        runner = _EpochStreamRunner(
            dataset=train_ds,
            batch_size=dl_batch,
            drop_last=len(train_ds) >= dl_batch,
            num_workers=dl_workers,
            pin_memory=pin_memory,
            seq_len=seq_len,
        )
        stream_runners["aalto_copy"] = runner
        stream_weights_map["aalto_copy"] = 1.0
        val_loader = (
            DataLoader(
                val_ds,
                batch_size=min(micro_batch_req, max(1, len(val_ds))),
                shuffle=False,
                num_workers=0,
                pin_memory=pin_memory,
                collate_fn=partial(collate_sequences, max_seq_len=seq_len),
            )
            if len(val_ds) > 0
            else None
        )
        batches_per_epoch = max(1, len(train_ds) // dl_batch)
        steps_per_epoch = max(1, batches_per_epoch // grad_accum_steps)
    else:
        klicke_dir = getattr(args, "klicke_dir", None)
        if not klicke_dir:
            raise ValueError("Stage 2 requires --klicke-dir")
        aalto_dir = getattr(args, "aalto_dir", None)
        ds_k_compose = ShardStreamingDataset(
            klicke_dir, split="train", task_mode_filter=1, seq_len=seq_len, shuffle=True, seed=seed + 100
        )
        ds_k_copy = ShardStreamingDataset(
            klicke_dir, split="train", task_mode_filter=0, seq_len=seq_len, shuffle=True, seed=seed + 200
        )
        ds_aalto = (
            ShardStreamingDataset(
                aalto_dir, split="train", task_mode_filter=0, seq_len=seq_len, shuffle=True, seed=seed + 300
            )
            if aalto_dir
            else None
        )
        val_ds = ShardStreamingDataset(klicke_dir, split="val", seq_len=seq_len, shuffle=False, seed=seed)
        val_loader = (
            DataLoader(
                val_ds,
                batch_size=min(micro_batch_req, max(1, len(val_ds))),
                shuffle=False,
                num_workers=0,
                pin_memory=pin_memory,
                collate_fn=partial(collate_sequences, max_seq_len=seq_len),
            )
            if len(val_ds) > 0
            else None
        )

        raw_streams = [
            ("klicke_compose", 0.70, ds_k_compose),
            ("klicke_copy", 0.15, ds_k_copy),
            ("aalto_copy", 0.15, ds_aalto),
        ]
        active_streams = [(name, w, ds) for name, w, ds in raw_streams if ds is not None and len(ds) > 0]
        if not active_streams:
            raise RuntimeError("Stage 2 found zero training sequences across KLiCKe/Aalto")
        total_w = sum(w for _, w, _ in active_streams)
        steps_per_epoch = 1
        for name, w, ds in active_streams:
            dl_batch = min(micro_batch_req, max(1, len(ds)))
            dl_workers = min(num_workers, len(ds.shards)) if num_workers > 0 else 0
            runner = _EpochStreamRunner(
                dataset=ds,
                batch_size=dl_batch,
                drop_last=len(ds) >= dl_batch,
                num_workers=dl_workers,
                pin_memory=pin_memory,
                seq_len=seq_len,
            )
            stream_runners[name] = runner
            stream_weights_map[name] = w / total_w
            if name == "klicke_compose":
                batches_per_epoch = max(1, len(ds) // dl_batch)
                steps_per_epoch = max(1, batches_per_epoch // grad_accum_steps)

    max_steps_arg = getattr(args, "max_steps", None)
    epochs_arg = int(getattr(args, "epochs", 3))
    total_steps = int(max_steps_arg) if max_steps_arg is not None else epochs_arg * steps_per_epoch
    warmup_steps = max(1, int(0.05 * total_steps)) if total_steps > 4 else 0

    if args.stage == 1:
        lr_arg = getattr(args, "lr", None)
        lr = float(lr_arg) if lr_arg is not None else 1.5e-3
        min_ratio = 5e-5 / lr
        decay_params = [p for n, p in base_model.named_parameters() if p.ndim >= 2 and not n.endswith(".bias")]
        no_decay_params = [p for n, p in base_model.named_parameters() if p.ndim < 2 or n.endswith(".bias")]
        param_groups = [
            {"params": decay_params, "lr": lr, "base_lr": lr, "weight_decay": 0.02},
            {"params": no_decay_params, "lr": lr, "base_lr": lr, "weight_decay": 0.0},
        ]
    else:
        backbone_lr_arg = getattr(args, "backbone_lr", None)
        head_lr_arg = getattr(args, "head_lr", None)
        backbone_lr = float(backbone_lr_arg) if backbone_lr_arg is not None else 1.0e-4
        head_lr = float(head_lr_arg) if head_lr_arg is not None else 3.0e-4
        min_ratio = 0.1
        param_groups = build_stage2_param_groups(base_model, backbone_lr, head_lr, weight_decay=0.02)

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))

    mix_rng = random.Random(seed)
    stream_names = list(stream_runners.keys())
    stream_weights = [stream_weights_map[n] for n in stream_names]

    patience_arg = int(getattr(args, "patience", 4))
    best_val_nll = float("inf")
    patience_left = patience_arg
    history: list[dict[str, float]] = []
    start_step = 0
    completed_steps = 0
    last_loss_val = float("nan")
    early_stopped = False

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        ckpt_stage = int(ckpt.get("stage", args.stage))
        if ckpt_stage != int(args.stage):
            raise ValueError(
                f"Resume checkpoint {resume_path} is stage {ckpt_stage}, expected stage {args.stage}"
            )
        base_model.load_state_dict(ckpt["model_state_dict"])
        base_model.set_dropout(dropout)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0))
        completed_steps = start_step
        best_val_nll = float(ckpt.get("best_val_nll", float("inf")))
        patience_left = int(ckpt.get("patience_left", patience_arg))
        history = list(ckpt.get("history", []))
        last_loss_val = float(ckpt.get("last_loss", float("nan")))
        early_stopped = bool(ckpt.get("early_stopped", False))

        saved_stream_state = ckpt.get("stream_state", {})
        for name, runner in stream_runners.items():
            if name in saved_stream_state:
                runner.restore(saved_stream_state[name])

        if "rng_state" in ckpt:
            _restore_rng_state(ckpt["rng_state"], mix_rng, device)

        print(
            f"[train] Resumed stage={args.stage} from {resume_path} at step={start_step}/{total_steps}",
            file=sys.stderr,
            flush=True,
        )

    t_start = time.perf_counter()
    base_model.train()

    eval_every_arg = getattr(args, "eval_every", None)
    eval_every = (
        int(eval_every_arg)
        if eval_every_arg is not None
        else max(1, min(steps_per_epoch, max(1, total_steps // 2)))
    )
    save_every_arg = getattr(args, "save_every", None)
    save_every = int(save_every_arg) if save_every_arg is not None else 250
    early_stop_flag = bool(getattr(args, "early_stop", False))
    force_self_cond = bool(getattr(args, "force_self_cond", False))

    def _build_ckpt_payload(step_num: int, is_early_stopped: bool = False) -> dict[str, Any]:
        return {
            "stage": int(args.stage),
            "step": int(step_num),
            "total_steps": int(total_steps),
            "model_state_dict": base_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "last_loss": float(last_loss_val),
            "best_val_nll": float(best_val_nll),
            "val_nll": float(best_val_nll),
            "patience_left": int(patience_left),
            "history": list(history),
            "early_stopped": bool(is_early_stopped),
            "rng_state": _capture_rng_state(mix_rng),
            "stream_state": {name: runner.state_dict() for name, runner in stream_runners.items()},
        }

    if not early_stopped and start_step < total_steps:
        for step in range(start_step, total_steps):
            progress = float(step) / float(max(1, total_steps - 1)) if total_steps > 1 else 1.0

            # Stage 2 embedding freeze during first 20% steps.
            if args.stage == 2:
                set_key_embeddings_frozen(base_model, frozen=(progress < 0.20))

            # LR schedule
            mult = cosine_lr_multiplier(step, total_steps, warmup_steps, min_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * mult

            # Stage 2 Two-Pass Parallel Self-Conditioning in final 30% steps (or forced for smoke).
            p_ss = 0.0
            if args.stage == 2 and (force_self_cond or progress >= 0.70):
                p_ss = 0.35 if force_self_cond else 0.35 * ((progress - 0.70) / 0.30)

            lambda_ent = 0.02 if (args.stage == 1 and progress < 0.10) else 0.0

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_nll = 0.0
            accum_nll_iki = 0.0
            accum_nll_dwell = 0.0
            accum_entropy = 0.0

            for _micro in range(grad_accum_steps):
                chosen_name = mix_rng.choices(stream_names, weights=stream_weights, k=1)[0]
                batch = stream_runners[chosen_name].next_batch()

                cat_ids = batch["cat_ids"].to(device, non_blocking=pin_memory)
                cont_feats = batch["cont_feats"].to(device, non_blocking=pin_memory)
                iki_ms = batch["iki_ms"].to(device, non_blocking=pin_memory)
                dwell_ms = batch["dwell_ms"].to(device, non_blocking=pin_memory)
                valid_mask = batch["valid_mask"].to(device, non_blocking=pin_memory)
                iki_valid_mask = batch["iki_valid_mask"].to(device, non_blocking=pin_memory)
                active_wpm = batch["active_wpm"].to(device, non_blocking=pin_memory)

                cont_aug, ema_0 = apply_training_augmentations(cont_feats, valid_mask, active_wpm)

                if p_ss > 0.0:
                    cont_aug = apply_two_pass_self_conditioning(
                        base_model,
                        cat_ids,
                        cont_aug,
                        valid_mask,
                        ema_0,
                        p_ss=p_ss,
                        use_bf16=use_bf16,
                    )

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    mdn_params = train_forward_fn(cat_ids, cont_aug)

                loss_out = bivariate_lognormal_mdn_loss(
                    mdn_params,
                    iki_ms,
                    dwell_ms,
                    valid_mask,
                    iki_valid_mask,
                    dequantize=True,
                    lambda_ent=lambda_ent,
                    h_min=1.2,
                )
                micro_loss = loss_out["loss"]
                if not torch.isfinite(micro_loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}: {micro_loss.item()}")

                scaled_loss = micro_loss / float(grad_accum_steps)
                scaled_loss.backward()

                accum_loss += float(micro_loss.item()) / float(grad_accum_steps)
                accum_nll += float(loss_out["nll"].item()) / float(grad_accum_steps)
                accum_nll_iki += float(loss_out["nll_iki"].item()) / float(grad_accum_steps)
                accum_nll_dwell += float(loss_out["nll_dwell"].item()) / float(grad_accum_steps)
                accum_entropy += float(loss_out["entropy_pi"].item()) / float(grad_accum_steps)

            nn.utils.clip_grad_norm_(base_model.parameters(), max_norm=1.0)
            optimizer.step()

            completed_steps = step + 1
            last_loss_val = accum_loss
            step_rec: dict[str, float] = {
                "step": float(completed_steps),
                "loss": last_loss_val,
                "nll": accum_nll,
                "nll_iki": accum_nll_iki,
                "nll_dwell": accum_nll_dwell,
                "entropy_pi": accum_entropy,
                "p_ss": p_ss,
                "lr_mult": mult,
            }

            did_eval = (completed_steps % eval_every == 0) or (completed_steps == total_steps)
            if did_eval:
                val_metrics = evaluate_loader(
                    base_model, val_loader, device, use_bf16, non_blocking=pin_memory
                )
                step_rec.update(val_metrics)
                history.append(step_rec)
                metric_for_best = val_metrics.get("val_nll", last_loss_val)
                if metric_for_best < best_val_nll:
                    best_val_nll = metric_for_best
                    patience_left = patience_arg
                    _atomic_torch_save(
                        _build_ckpt_payload(completed_steps, is_early_stopped=False),
                        out_dir / "best.pt",
                        mirror_dir=mirror_dir,
                    )
                else:
                    patience_left -= 1
                    if early_stop_flag and patience_left <= 0:
                        early_stopped = True
            elif completed_steps % max(1, eval_every // 2) == 0:
                history.append(step_rec)

            should_save_latest = (
                (save_every > 0 and completed_steps % save_every == 0)
                or did_eval
                or early_stopped
            )
            if should_save_latest:
                _atomic_torch_save(
                    _build_ckpt_payload(completed_steps, is_early_stopped=early_stopped),
                    out_dir / "latest.pt",
                    mirror_dir=mirror_dir,
                )

            if early_stopped:
                break

    set_key_embeddings_frozen(base_model, frozen=False)
    final_payload = _build_ckpt_payload(completed_steps, is_early_stopped=early_stopped)
    _atomic_torch_save(final_payload, out_dir / "latest.pt", mirror_dir=mirror_dir)
    _atomic_torch_save(final_payload, out_dir / "last.pt", mirror_dir=mirror_dir)

    elapsed = round(time.perf_counter() - t_start, 3)
    summary = {
        "stage": int(args.stage),
        "device": str(device),
        "gpu_preset": gpu_preset,
        "precision": "bf16" if use_bf16 else "fp32",
        "tf32_enabled": device.type == "cuda",
        "micro_batch_size": micro_batch_req,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": micro_batch_req * grad_accum_steps,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "param_count": base_model.count_parameters(),
        "total_steps": completed_steps,
        "target_steps": total_steps,
        "resumed_from": str(resume_path) if resume_path is not None else None,
        "early_stopped": early_stopped,
        "elapsed_sec": elapsed,
        "final_loss": last_loss_val if math.isfinite(last_loss_val) else None,
        "best_val_nll": best_val_nll if math.isfinite(best_val_nll) else None,
        "history": history,
    }
    _atomic_write_text(
        json.dumps(summary, indent=2) + "\n",
        out_dir / "train_metrics.json",
        mirror_dir=mirror_dir,
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train RhythmGPT-1M (Stage 1 or Stage 2)")
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True)
    parser.add_argument("--aalto-dir", type=Path, default=None)
    parser.add_argument("--klicke-dir", type=Path, default=None)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ckpt-mirror-dir", type=Path, default=None, help="Optional secondary dir (e.g. Google Drive) to atomically mirror checkpoints")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None, help="Micro-batch size (defaults to gpu-preset)")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Gradient accumulation steps (defaults to gpu-preset)")
    parser.add_argument("--gpu-preset", type=str, choices=["auto", "a100", "h100", "l4"], default="auto")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (CUDA default 4, CPU default 0)")
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=None, help="Pin host memory for CUDA transfers")
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=250, help="Save latest.pt every N optimizer steps (0 disables intermediate saves)")
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--early-stop", action="store_true")
    parser.add_argument("--force-self-cond", action="store_true")
    parser.add_argument("--resume", type=Path, default=None, help="Resume explicitly from a checkpoint .pt path")
    parser.add_argument("--auto-resume", action="store_true", help="Automatically resume from latest.pt or last.pt in out-dir (or mirror-dir)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--precision", type=str, choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--spec", type=Path, default=None)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    summary = train(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
