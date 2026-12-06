"""Byte-level Python <-> TypeScript feature parity tests."""

import json
from pathlib import Path

import numpy as np

from ml.features import extract_features, extract_static_features, load_model_spec

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_PATH = ROOT / "tests" / "fixtures" / "feature_parity_golden.json"


def test_python_ts_feature_parity_golden():
    spec = load_model_spec()
    with GOLDEN_PATH.open("r", encoding="utf-8") as fh:
        golden = json.load(fh)

    assert len(golden["cases"]) == 5
    overall_max_diff = 0.0

    for tc in golden["cases"]:
        cat_ids, cont_feats = extract_features(
            tc["steps"],
            spec=spec,
            task_mode=tc["task_mode"],
            target_wpm=float(tc["target_wpm"]),
        )
        expected_cat = np.asarray(tc["expected_cat_ids"], dtype=np.int64)
        expected_cont = np.asarray(tc["expected_cont_feats"], dtype=np.float32)

        assert cat_ids.shape == expected_cat.shape, f"{tc['name']} cat shape mismatch"
        assert cont_feats.shape == expected_cont.shape, f"{tc['name']} cont shape mismatch"

        # Hard assertion: cat_ids 100% exact equality.
        assert np.array_equal(cat_ids, expected_cat), f"{tc['name']} cat_ids mismatch"

        # Hard assertion: max |cont_feats_py - cont_feats_ts| < 1e-6.
        diff = float(np.max(np.abs(cont_feats.astype(np.float64) - expected_cont.astype(np.float64))))
        overall_max_diff = max(overall_max_diff, diff)
        assert diff < 1e-6, f"{tc['name']} max cont diff {diff} >= 1e-6"

        # Also check static feature extraction consistency.
        s_cat, s_cont = extract_static_features(
            tc["steps"],
            spec=spec,
            task_mode=tc["task_mode"],
            target_wpm=float(tc["target_wpm"]),
        )
        assert np.array_equal(s_cat, cat_ids)
        assert np.allclose(s_cont[:, :24], cont_feats[:, :24], atol=0.0, rtol=0.0)
        assert np.all(s_cont[:, 24:27] == 0.0)

    print(f"Parity verified across 5 cases; max |cont_py - cont_ts| = {overall_max_diff:.3e}")
