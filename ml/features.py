"""Shared RhythmGPT-1M feature extraction aligned byte-for-byte with TypeScript."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DEFAULT_SPEC_PATH = Path(__file__).resolve().parent.parent / "models" / "model_spec.json"

_RE_SENT_PUNCT_BEFORE = re.compile(r"[.!?;:]\s*\Z")
_RE_CLAUSE_PUNCT_BEFORE = re.compile(r"[,—\-]\s+\Z")
_SENTENCE_SPLIT_CHARS = ("\n", ".", "!", "?", ";", ":")


@dataclass(frozen=True)
class CompiledSpec:
    raw: dict[str, Any]
    key_to_id: dict[str, int]
    hand_to_id: dict[str, int]
    finger_to_id: dict[str, int]
    char_class_to_id: dict[str, int]
    boundary_to_id: dict[str, int]
    task_mode_to_id: dict[str, int]
    key_id_to_code: list[str]
    key_id_to_coords: list[tuple[float, float] | None]
    key_id_to_hand_id: list[int]
    key_id_to_finger_id: list[int]
    char_to_physical: dict[str, tuple[str, int]]
    physical_to_char: dict[tuple[str, int], str]
    legacy_keycode_to_ansi: dict[str, str]
    kupa_alias_to_ansi: dict[str, str]
    modifier_codes: frozenset[str]
    modifier_keycodes: frozenset[int]
    norm: dict[str, float]


def load_model_spec(path: Path | str | None = None) -> CompiledSpec:
    spec_path = Path(path) if path is not None else DEFAULT_SPEC_PATH
    with spec_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return compile_model_spec(raw)


def compile_model_spec(raw: Mapping[str, Any]) -> CompiledSpec:
    raw_dict = dict(raw)
    key_vocab: list[str] = list(raw_dict["key_vocab"])
    hand_vocab: list[str] = list(raw_dict["hand_vocab"])
    finger_vocab: list[str] = list(raw_dict["finger_vocab"])
    char_class_vocab: list[str] = list(raw_dict["char_class_vocab"])
    boundary_vocab: list[str] = list(raw_dict["boundary_vocab"])
    task_mode_vocab: list[str] = list(raw_dict["task_mode_vocab"])

    key_to_id = {k: i for i, k in enumerate(key_vocab)}
    hand_to_id = {h: i for i, h in enumerate(hand_vocab)}
    finger_to_id = {f: i for i, f in enumerate(finger_vocab)}
    char_class_to_id = {c: i for i, c in enumerate(char_class_vocab)}
    boundary_to_id = {b: i for i, b in enumerate(boundary_vocab)}
    task_mode_to_id = {t: i for i, t in enumerate(task_mode_vocab)}

    ansi_coords = raw_dict["ansi_key_coords"]
    ansi_hand = raw_dict["ansi_key_hand"]
    ansi_finger = raw_dict["ansi_key_finger"]

    key_id_to_coords: list[tuple[float, float] | None] = []
    key_id_to_hand_id: list[int] = []
    key_id_to_finger_id: list[int] = []
    for kid, code in enumerate(key_vocab):
        if kid < 4:
            key_id_to_coords.append(None)
            key_id_to_hand_id.append(0)
            key_id_to_finger_id.append(0)
        else:
            c = ansi_coords[code]
            key_id_to_coords.append((float(c[0]), float(c[1])))
            key_id_to_hand_id.append(hand_to_id[ansi_hand[code]])
            key_id_to_finger_id.append(finger_to_id[ansi_finger[code]])

    char_to_physical = {
        ch: (info["code"], int(info["shifted"]))
        for ch, info in raw_dict["char_to_physical"].items()
    }
    physical_to_char: dict[tuple[str, int], str] = {}
    for ch, pair in char_to_physical.items():
        physical_to_char.setdefault(pair, ch)
    norm = {k: float(v) for k, v in raw_dict["normalization"].items()}

    return CompiledSpec(
        raw=raw_dict,
        key_to_id=key_to_id,
        hand_to_id=hand_to_id,
        finger_to_id=finger_to_id,
        char_class_to_id=char_class_to_id,
        boundary_to_id=boundary_to_id,
        task_mode_to_id=task_mode_to_id,
        key_id_to_code=key_vocab,
        key_id_to_coords=key_id_to_coords,
        key_id_to_hand_id=key_id_to_hand_id,
        key_id_to_finger_id=key_id_to_finger_id,
        char_to_physical=char_to_physical,
        physical_to_char=physical_to_char,
        legacy_keycode_to_ansi=dict(raw_dict["legacy_keycode_to_ansi"]),
        kupa_alias_to_ansi=dict(raw_dict["kupa_alias_to_ansi"]),
        modifier_codes=frozenset(raw_dict["modifier_codes"]),
        modifier_keycodes=frozenset(int(x) for x in raw_dict["modifier_keycodes"]),
        norm=norm,
    )


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (48 <= code <= 57) or (65 <= code <= 90) or (97 <= code <= 122)


def classify_char_class(key_id: int, is_shifted: int, spec: CompiledSpec) -> int:
    if key_id < 4:
        return 0  # PAD_OR_UNK
    code = spec.key_id_to_code[key_id]
    if code == "Backspace":
        return 6  # BACKSPACE
    if code == "Enter":
        return 5  # ENTER
    if code == "Space":
        return 4  # SPACE
    if code.startswith("Key"):
        return 2 if is_shifted else 1  # UPPER_ALPHA / LOWER_ALPHA
    if code.startswith("Digit") and not is_shifted:
        return 3  # DIGIT
    if (
        (code == "Period" and not is_shifted)
        or (code == "Digit1" and is_shifted)
        or (code == "Slash" and is_shifted)
        or code == "Semicolon"
    ):
        return 7  # SENTENCE_PUNCT
    return 8  # OTHER_PUNCT


def classify_boundary(kind: str, char_class_id: int, before: str) -> int:
    if kind == "backspace" or char_class_id == 6:
        return 0  # BACKSPACING
    if kind == "enter" or char_class_id == 5:
        return 1  # NEWLINE
    if char_class_id == 4:
        return 2  # WHITESPACE
    if before == "" or before.endswith("\n"):
        return 3  # SEQ_OR_PARA_START
    is_punct = char_class_id in (7, 8)
    if not is_punct and _RE_SENT_PUNCT_BEFORE.search(before):
        return 4  # AFTER_SENT_PUNCT
    if not is_punct and _RE_CLAUSE_PUNCT_BEFORE.search(before):
        return 5  # AFTER_CLAUSE_PUNCT
    if char_class_id in (1, 2, 3) and not (before and _is_ascii_alnum(before[-1])):
        return 6  # WORD_START
    return 7  # WORD_MIDDLE_OR_PUNCT


def chars_since_sentence_start(before: str) -> int:
    last_idx = -1
    for delim in _SENTENCE_SPLIT_CHARS:
        idx = before.rfind(delim)
        if idx > last_idx:
            last_idx = idx
    tail = before[last_idx + 1 :].lstrip(" \t")
    return len(tail)


def resolve_step_key(step: Mapping[str, Any], spec: CompiledSpec) -> tuple[int, int, str]:
    """Return (key_id, is_shifted, kind)."""
    kind = str(step["kind"])
    if kind == "backspace":
        return spec.key_to_id["Backspace"], 0, "backspace"
    if kind == "enter":
        return spec.key_to_id["Enter"], 0, "enter"
    if kind == "character":
        ch = step.get("character")
        if isinstance(ch, str) and ch in spec.char_to_physical:
            code, shifted = spec.char_to_physical[ch]
            return spec.key_to_id.get(code, 3), shifted, "character"
        code = step.get("key_code")
        shifted = int(step.get("is_shifted", 0))
        if isinstance(code, str) and code in spec.key_to_id:
            return spec.key_to_id[code], shifted, "character"
        return 3, shifted, "character"
    raise ValueError(f"Unsupported step kind: {kind}")


def compute_initial_ema(target_wpm: float, spec: CompiledSpec) -> float:
    n = spec.norm
    clamped = clamp(float(target_wpm), n["wpm_min"], n["wpm_max"])
    return (math.log(n["wpm_ms_num"] / clamped) - n["iki_log_mean"]) / n["iki_log_std"]


def extract_static_features(
    steps: Sequence[Mapping[str, Any]],
    spec: CompiledSpec | None = None,
    task_mode: str | int = "compose",
    target_wpm: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    if spec is None:
        spec = load_model_spec()
    n_steps = len(steps)
    cat_ids = np.zeros((n_steps, 12), dtype=np.int64)
    cont_feats = np.zeros((n_steps, 28), dtype=np.float32)
    if n_steps == 0:
        return cat_ids, cont_feats

    task_mode_id = (
        int(task_mode)
        if isinstance(task_mode, (int, np.integer))
        else spec.task_mode_to_id.get(str(task_mode), 1)
    )
    norm = spec.norm
    clamped_wpm = clamp(float(target_wpm), norm["wpm_min"], norm["wpm_max"])
    target_log_wpm = math.log(clamped_wpm / norm["wpm_ref"])
    ema_0 = compute_initial_ema(clamped_wpm, spec)

    key_ids = [0] * n_steps
    shifted_arr = [0] * n_steps
    kinds = [""] * n_steps
    hand_ids = [0] * n_steps
    finger_ids = [0] * n_steps
    char_classes = [0] * n_steps
    boundaries = [0] * n_steps
    befores = [""] * n_steps

    for t, step in enumerate(steps):
        kid, shifted, kind = resolve_step_key(step, spec)
        before = str(step.get("before", ""))
        cc = classify_char_class(kid, shifted, spec)
        bd = classify_boundary(kind, cc, before)
        key_ids[t] = kid
        shifted_arr[t] = shifted
        kinds[t] = kind
        hand_ids[t] = spec.key_id_to_hand_id[kid]
        finger_ids[t] = spec.key_id_to_finger_id[kid]
        char_classes[t] = cc
        boundaries[t] = bd
        befores[t] = before

    # Precompute will_be_deleted and is_phrase_revision_bs via deterministic stack simulation.
    will_be_deleted = [0.0] * n_steps
    is_phrase_revision_bs = [0.0] * n_steps
    consec_bs_arr = [0] * n_steps

    char_stack: list[tuple[int, str]] = []
    bs_runs: list[tuple[int, int, bool]] = []  # (start, end, deletes_space)
    run_start = -1
    run_deletes_space = False
    consec_bs = 0

    del_window = int(norm["will_be_deleted_window"])
    min_rev_len = int(norm["phrase_rev_bs_min_len"])

    for t, step in enumerate(steps):
        kind = kinds[t]
        if kind == "backspace":
            consec_bs += 1
            consec_bs_arr[t] = consec_bs
            if run_start == -1:
                run_start = t
                run_deletes_space = False
            if char_stack:
                pushed_t, pushed_ch = char_stack.pop()
                if t - pushed_t <= del_window:
                    will_be_deleted[pushed_t] = 1.0
                if pushed_ch == " ":
                    run_deletes_space = True
        else:
            if run_start != -1:
                bs_runs.append((run_start, t, run_deletes_space))
                run_start = -1
                run_deletes_space = False
            consec_bs = 0
            consec_bs_arr[t] = 0
            if kind == "enter":
                char_stack.append((t, "\n"))
            elif kind == "character":
                ch = step.get("character")
                if not isinstance(ch, str):
                    ch = ""
                char_stack.append((t, ch))

    if run_start != -1:
        bs_runs.append((run_start, n_steps, run_deletes_space))

    for start, end, deletes_space in bs_runs:
        burst_len = end - start
        has_cog_hint = steps[start].get("pauseHint") == "cognitive"
        if burst_len >= min_rev_len or deletes_space or has_cog_hint:
            is_phrase_revision_bs[start] = 1.0

    # Precompute alnum flag for forward scan.
    is_alnum = [cc in (1, 2, 3) for cc in char_classes]
    word_len_cap = int(norm["word_len_cap"])
    sent_pos_cap = int(norm["sentence_pos_cap"])
    consec_bs_cap = int(norm["consec_bs_cap"])
    log_word_denom = math.log(1.0 + word_len_cap)
    log_sent_denom = math.log(1.0 + sent_pos_cap)
    log_bs_denom = math.log(1.0 + consec_bs_cap)

    for t in range(n_steps):
        kid = key_ids[t]
        pkid = 1 if t == 0 else key_ids[t - 1]
        nkid = 2 if t == n_steps - 1 else key_ids[t + 1]

        hid = hand_ids[t]
        phid = 0 if t == 0 else hand_ids[t - 1]
        nhid = 0 if t == n_steps - 1 else hand_ids[t + 1]

        fid = finger_ids[t]
        pfid = 0 if t == 0 else finger_ids[t - 1]
        nfid = 0 if t == n_steps - 1 else finger_ids[t + 1]

        cat_ids[t, 0] = kid
        cat_ids[t, 1] = pkid
        cat_ids[t, 2] = nkid
        cat_ids[t, 3] = hid
        cat_ids[t, 4] = phid
        cat_ids[t, 5] = nhid
        cat_ids[t, 6] = fid
        cat_ids[t, 7] = pfid
        cat_ids[t, 8] = nfid
        cat_ids[t, 9] = char_classes[t]
        cat_ids[t, 10] = boundaries[t]
        cat_ids[t, 11] = task_mode_id

        coords = spec.key_id_to_coords[kid]
        pcoords = spec.key_id_to_coords[pkid] if t > 0 else None
        ncoords = spec.key_id_to_coords[nkid] if t < n_steps - 1 else None

        if coords is not None and pcoords is not None:
            dx = coords[0] - pcoords[0]
            dy = coords[1] - pcoords[1]
            dist_prev = math.hypot(dx, dy) / norm["dist_scale"]
            dx_prev = dx / norm["dx_scale"]
            dy_prev = dy / norm["dy_scale"]
        else:
            dist_prev = 0.0
            dx_prev = 0.0
            dy_prev = 0.0

        if coords is not None and ncoords is not None:
            dist_next = math.hypot(ncoords[0] - coords[0], ncoords[1] - coords[1]) / norm["dist_scale"]
        else:
            dist_next = 0.0

        key_y_norm = (coords[1] - norm["key_y_center"]) / norm["key_y_scale"] if coords is not None else 0.0

        same_hand_prev = 1.0 if (t > 0 and hid in (1, 2) and phid == hid) else 0.0
        same_hand_next = 1.0 if (t < n_steps - 1 and hid in (1, 2) and nhid == hid) else 0.0
        same_finger_prev = 1.0 if (t > 0 and fid not in (0, 5) and pfid == fid) else 0.0
        same_finger_next = 1.0 if (t < n_steps - 1 and fid not in (0, 5) and nfid == fid) else 0.0
        same_key_prev = 1.0 if (t > 0 and kid >= 4 and pkid == kid) else 0.0
        same_key_next = 1.0 if (t < n_steps - 1 and kid >= 4 and nkid == kid) else 0.0

        sh = shifted_arr[t]
        sh_prev_chg = 1.0 if (t > 0 and sh != shifted_arr[t - 1]) else 0.0
        sh_next_chg = 1.0 if (t < n_steps - 1 and sh != shifted_arr[t + 1]) else 0.0

        if is_alnum[t]:
            before = befores[t]
            pos_in_word = 0
            idx_b = len(before) - 1
            while idx_b >= 0 and _is_ascii_alnum(before[idx_b]):
                pos_in_word += 1
                idx_b -= 1
            chars_left = 0
            idx_f = t + 1
            while idx_f < n_steps and kinds[idx_f] == "character" and is_alnum[idx_f]:
                chars_left += 1
                idx_f += 1
            word_len = pos_in_word + 1 + chars_left
            word_len_norm = math.log(1.0 + min(word_len, word_len_cap)) / log_word_denom
            pos_in_word_norm = (pos_in_word / (word_len - 1)) if word_len > 1 else 0.0
            chars_left_norm = math.log(1.0 + min(chars_left, word_len_cap)) / log_word_denom
        else:
            word_len_norm = 0.0
            pos_in_word_norm = 0.0
            chars_left_norm = 0.0

        sent_pos = chars_since_sentence_start(befores[t])
        sentence_pos_norm = math.log(1.0 + min(sent_pos, sent_pos_cap)) / log_sent_denom
        consec_bs_norm = math.log(1.0 + min(consec_bs_arr[t], consec_bs_cap)) / log_bs_denom
        is_post_bs = 1.0 if (t > 0 and kinds[t - 1] == "backspace" and kinds[t] != "backspace") else 0.0

        cont_feats[t, 0] = dist_prev
        cont_feats[t, 1] = dist_next
        cont_feats[t, 2] = dx_prev
        cont_feats[t, 3] = dy_prev
        cont_feats[t, 4] = key_y_norm
        cont_feats[t, 5] = same_hand_prev
        cont_feats[t, 6] = same_hand_next
        cont_feats[t, 7] = same_finger_prev
        cont_feats[t, 8] = same_finger_next
        cont_feats[t, 9] = same_key_prev
        cont_feats[t, 10] = same_key_next
        cont_feats[t, 11] = float(sh)
        cont_feats[t, 12] = sh_prev_chg
        cont_feats[t, 13] = sh_next_chg
        cont_feats[t, 14] = word_len_norm
        cont_feats[t, 15] = pos_in_word_norm
        cont_feats[t, 16] = chars_left_norm
        cont_feats[t, 17] = sentence_pos_norm
        cont_feats[t, 18] = consec_bs_norm
        cont_feats[t, 19] = is_post_bs
        cont_feats[t, 20] = will_be_deleted[t]
        cont_feats[t, 21] = is_phrase_revision_bs[t]
        cont_feats[t, 22] = target_log_wpm
        cont_feats[t, 23] = 1.0 if t == 0 else 0.0
        cont_feats[t, 24] = 0.0
        cont_feats[t, 25] = 0.0
        cont_feats[t, 26] = 0.0
        cont_feats[t, 27] = ema_0

    return cat_ids, cont_feats


def extract_features(
    steps: Sequence[Mapping[str, Any]],
    spec: CompiledSpec | None = None,
    task_mode: str | int = "compose",
    target_wpm: float = 60.0,
    iki_ms: Sequence[float] | None = None,
    dwell_ms: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if spec is None:
        spec = load_model_spec()
    cat_ids, cont_feats = extract_static_features(
        steps, spec=spec, task_mode=task_mode, target_wpm=target_wpm
    )
    n_steps = len(steps)
    if n_steps == 0:
        return cat_ids, cont_feats

    if iki_ms is None:
        iki_vals = [float(s.get("ikiMs", s.get("iki_ms", 155.0))) for s in steps]
    else:
        iki_vals = [float(x) for x in iki_ms]

    if dwell_ms is None:
        dwell_vals = [float(s.get("dwellMs", s.get("dwell_ms", 55.0))) for s in steps]
    else:
        dwell_vals = [float(x) for x in dwell_ms]

    if len(iki_vals) != n_steps or len(dwell_vals) != n_steps:
        raise ValueError("iki_ms and dwell_ms lengths must match steps length")

    norm = spec.norm
    ema = compute_initial_ema(target_wpm, spec)
    cont_feats[0, 24] = 0.0
    cont_feats[0, 25] = 0.0
    cont_feats[0, 26] = 0.0
    cont_feats[0, 27] = ema

    for t in range(1, n_steps):
        prev_iki = clamp(iki_vals[t - 1], norm["iki_min"], norm["iki_max"])
        prev_dwell = clamp(dwell_vals[t - 1], norm["dwell_min"], norm["dwell_max"])
        prev_log_iki = (math.log(prev_iki) - norm["iki_log_mean"]) / norm["iki_log_std"]
        prev_log_dwell = (math.log(prev_dwell) - norm["dwell_log_mean"]) / norm["dwell_log_std"]
        prev_rollover = 1.0 if (t >= 2 and dwell_vals[t - 2] > iki_vals[t - 1]) else 0.0
        ema = norm["ema_decay"] * ema + norm["ema_alpha"] * prev_log_iki

        cont_feats[t, 24] = prev_log_iki
        cont_feats[t, 25] = prev_log_dwell
        cont_feats[t, 26] = prev_rollover
        cont_feats[t, 27] = ema

    return cat_ids, cont_feats


def _code_and_shift_to_char(code: str, shifted: int, spec: CompiledSpec) -> str | None:
    return spec.physical_to_char.get((code, shifted))


def _compact_before_suffix(before: str) -> str:
    """Return minimal suffix of `before` needed by TS classifyWordPosition."""
    if before == "":
        return ""
    if before.endswith("\n"):
        return "\n"
    stripped = before.rstrip()
    if stripped:
        return stripped[-1] + before[len(stripped) :]
    return " "


def reconstruct_steps_from_tensors(
    cat_ids: np.ndarray,
    cont_feats: np.ndarray,
    spec: CompiledSpec,
    compact_before: bool = False,
) -> list[dict[str, Any]]:
    """Reconstruct TS-compatible Step dicts from ETL tensors for HeuristicRhythmProvider evaluation."""
    steps: list[dict[str, Any]] = []
    text = ""
    n_steps = int(cat_ids.shape[0])
    key_id_to_code = spec.key_id_to_code
    vocab_len = len(key_id_to_code)
    kids = cat_ids[:, 0].tolist()
    shifts = cont_feats[:, 11].tolist()
    rev_bs = cont_feats[:, 21].tolist()

    for t in range(n_steps):
        kid = int(kids[t])
        code = key_id_to_code[kid] if 0 <= kid < vocab_len else "<UNK>"
        shifted = 1 if float(shifts[t]) >= 0.5 else 0
        is_rev_bs = float(rev_bs[t]) >= 0.5
        before = text
        before_out = _compact_before_suffix(before) if compact_before else before

        if code == "Backspace":
            if text and not text.endswith("\n"):
                text = text[:-1]
            step: dict[str, Any] = {
                "kind": "backspace",
                "ikiMs": 150,
                "dwellMs": 50,
                "before": before_out,
                "after": "" if compact_before else text,
            }
            if is_rev_bs:
                step["pauseHint"] = "cognitive"
            steps.append(step)
        elif code == "Enter":
            text += "\n"
            steps.append({
                "kind": "enter",
                "ikiMs": 220,
                "dwellMs": 55,
                "before": before_out,
                "after": "" if compact_before else text,
            })
        else:
            ch = _code_and_shift_to_char(code, shifted, spec)
            if ch is None:
                ch = "a"
            text += ch
            steps.append({
                "kind": "character",
                "character": ch,
                "ikiMs": 155,
                "dwellMs": 55,
                "before": before_out,
                "after": "" if compact_before else text,
            })
    return steps
