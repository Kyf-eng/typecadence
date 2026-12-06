"""Offline unit tests for ml/download_data.py, ml/run_colab.sh, and ml/colab_train.ipynb."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

from ml.download_data import (
    AALTO_ZIP_URL,
    KLICKE_DRIVE_URL,
    KUPA_COMMIT,
    ArtifactSpec,
    DownloadError,
    run_download,
)
from ml.etl.build_kupa import run_kupa_etl
from ml.pack_colab_bundle import pack_colab_bundle

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "_raw"


class _FakeHTTPResponse(io.BytesIO):
    def __init__(self, payload: bytes, status: int, headers: dict[str, str]) -> None:
        super().__init__(payload)
        self.status = status
        self.headers = headers

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        self.close()


def test_download_dry_run_zero_network_and_subset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def _forbid_network(*args, **kwargs):
        raise AssertionError("Network call attempted during --dry-run")

    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    rep_all = run_download(out_dir=tmp_path / "raw", datasets=["all"], dry_run=True)
    assert rep_all["dry_run"] is True
    assert rep_all["kupa_commit"] == KUPA_COMMIT
    assert rep_all["datasets"] == ["aalto", "klicke", "kupa"]
    by_name = {a["name"]: a for a in rep_all["artifacts"]}
    assert by_name["Keystrokes.zip"]["url"] == AALTO_ZIP_URL
    assert by_name["WritingTask.zip"]["url"] == KLICKE_DRIVE_URL
    assert by_name["TypingTests.zip"]["url"] == KLICKE_DRIVE_URL
    assert KUPA_COMMIT in by_name["KUPA-KEYS-TASK-1.csv"]["url"]
    assert KUPA_COMMIT in by_name["KUPA-KEYS-TASK-2.csv"]["url"]
    assert KUPA_COMMIT in by_name["KUPA-KEYS-META.csv"]["url"]
    assert all(a["status"] == "planned" for a in rep_all["artifacts"])

    # CLI --dry-run subset test (zero network)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.download_data",
            "--out-dir",
            str(tmp_path / "cli_raw"),
            "--datasets",
            "aalto",
            "kupa",
            "--dry-run",
            "--json",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["datasets"] == ["aalto", "kupa"]
    assert len(cli_rep["artifacts"]) == 4


def test_download_http_range_resume_and_skip_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Pure offline Range HTTP mock (no real sockets or proxy dependencies).
    zip_src = tmp_path / "src_keystrokes.zip"
    with zipfile.ZipFile(zip_src, "w") as zf:
        zf.writestr("Keystrokes/files/metadata_participants.txt", "PARTICIPANT_ID\tKEYBOARD_LAYOUT\n100001\tQWERTY\n")
        zf.writestr("Keystrokes/files/100001_keystrokes.txt", "PARTICIPANT_ID\tLETTER\n100001\ta\n")
    zip_bytes = zip_src.read_bytes()
    csv_bytes = b"id,time,type,key_code\np1,1000,down,KeyA\n"

    payloads = {
        "https://offline.test/Keystrokes.zip": zip_bytes,
        "https://offline.test/KUPA-KEYS-TASK-1.csv": csv_bytes,
    }
    request_log: list[tuple[str, str | None]] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 60.0):
        url = req.full_url
        data = payloads[url]
        rng_hdr = req.get_header("Range")
        request_log.append((url, rng_hdr))
        if rng_hdr and rng_hdr.startswith("bytes="):
            start = int(rng_hdr[len("bytes="):].split("-", 1)[0])
            if start >= len(data):
                raise urllib.error.HTTPError(url, 416, "Range Not Satisfiable", {}, None)
            chunk = data[start:]
            return _FakeHTTPResponse(
                chunk,
                206,
                {
                    "Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}",
                    "Content-Length": str(len(chunk)),
                },
            )
        return _FakeHTTPResponse(data, 200, {"Content-Length": str(len(data))})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    catalog = {
        "aalto": [
            ArtifactSpec(
                dataset="aalto",
                name="Keystrokes.zip",
                url="https://offline.test/Keystrokes.zip",
                rel_path="aalto/Keystrokes.zip",
                expected_size=len(zip_bytes),
                kind="zip",
                required_zip_hint="metadata_participants.txt",
            )
        ],
        "kupa": [
            ArtifactSpec(
                dataset="kupa",
                name="KUPA-KEYS-TASK-1.csv",
                url="https://offline.test/KUPA-KEYS-TASK-1.csv",
                rel_path="kupa/KUPA-KEYS-TASK-1.csv",
                expected_size=len(csv_bytes),
                kind="csv",
                required_csv_cols=("id", "time", "type", "key_code"),
            )
        ],
        "klicke": [],
    }

    out_dir = tmp_path / "dl"
    part_path = out_dir / "aalto" / "Keystrokes.zip.part"
    part_path.parent.mkdir(parents=True, exist_ok=True)
    half = len(zip_bytes) // 2
    part_path.write_bytes(zip_bytes[:half])

    rep1 = run_download(out_dir=out_dir, datasets=["aalto", "kupa"], catalog=catalog)
    arts1 = {a["name"]: a for a in rep1["artifacts"]}
    assert arts1["Keystrokes.zip"]["status"] == "resumed"
    assert arts1["Keystrokes.zip"]["bytes_downloaded"] == len(zip_bytes) - half
    assert arts1["KUPA-KEYS-TASK-1.csv"]["status"] == "downloaded"
    assert (out_dir / "aalto" / "Keystrokes.zip").read_bytes() == zip_bytes
    assert not part_path.exists()
    assert request_log[0] == ("https://offline.test/Keystrokes.zip", f"bytes={half}-")

    # Second run skips both validated files with zero HTTP requests
    reqs_before = len(request_log)
    rep2 = run_download(out_dir=out_dir, datasets=["aalto", "kupa"], catalog=catalog)
    assert len(request_log) == reqs_before
    arts2 = {a["name"]: a for a in rep2["artifacts"]}
    assert arts2["Keystrokes.zip"]["status"] == "skipped_valid"
    assert arts2["KUPA-KEYS-TASK-1.csv"]["status"] == "skipped_valid"


def test_klicke_preplaced_skip_and_rate_limit_guidance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    w_zip = tmp_path / "src_klicke" / "WritingTask.zip"
    c_zip = tmp_path / "src_klicke" / "TypingTests.zip"
    w_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(w_zip, "w") as zf:
        zf.writestr("WritingTask/keystrokelogs/csv/10010800.csv", "DownTime,UpTime\n1,2\n")
    with zipfile.ZipFile(c_zip, "w") as zf:
        zf.writestr("TypingTests/csv/10010800_TYPING3_1.csv", "DownTime,UpTime\n1,2\n")

    custom_catalog = {
        "aalto": [],
        "kupa": [],
        "klicke": [
            ArtifactSpec(
                dataset="klicke",
                name="WritingTask.zip",
                url=KLICKE_DRIVE_URL,
                rel_path="klicke/WritingTask.zip",
                expected_size=w_zip.stat().st_size,
                kind="zip",
                required_zip_hint=".csv",
            ),
            ArtifactSpec(
                dataset="klicke",
                name="TypingTests.zip",
                url=KLICKE_DRIVE_URL,
                rel_path="klicke/TypingTests.zip",
                expected_size=c_zip.stat().st_size,
                kind="zip",
                required_zip_hint="TYPING3_1",
            ),
        ],
    }

    # Pre-placed files via klicke_source_dir are copied, validated, and skipped without calling gdown.
    rep = run_download(
        out_dir=tmp_path / "dl",
        datasets=["klicke"],
        klicke_source_dir=w_zip.parent,
        catalog=custom_catalog,
    )
    assert all(a["status"] == "skipped_valid" for a in rep["artifacts"])

    # When missing and gdown fails/rate-limits, raise DownloadError with clear Drive instructions.
    class _FakeGdown:
        @staticmethod
        def download_folder(**kwargs):
            raise RuntimeError("Too many users have viewed or downloaded this file recently")

    import importlib
    monkeypatch.setattr(importlib, "import_module", lambda name: _FakeGdown if name == "gdown" else importlib.__import__(name))

    with pytest.raises(DownloadError) as exc_info:
        run_download(out_dir=tmp_path / "dl_missing", datasets=["klicke"], catalog=custom_catalog)
    msg = str(exc_info.value)
    assert KLICKE_DRIVE_URL in msg
    assert "WritingTask.zip" in msg
    assert "TypingTests.zip" in msg
    assert "699,610,000" in msg
    assert "249,855,984" in msg


def test_run_colab_sh_phases_and_skip_logic(tmp_path: Path):
    # 1. Dry-run verification of --phase etl and --phase train --gpu-preset l4
    etl_dry = subprocess.run(
        ["bash", "ml/run_colab.sh", "--phase", "etl", "--dry-run"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "ml.download_data" in etl_dry.stdout
    assert "ml.etl.build_aalto" in etl_dry.stdout
    assert "--zip-file" in etl_dry.stdout
    assert "ml.etl.build_klicke" in etl_dry.stdout
    assert "--writing-zip" in etl_dry.stdout
    assert "ml.etl.build_kupa" in etl_dry.stdout

    train_dry = subprocess.run(
        ["bash", "ml/run_colab.sh", "--phase", "train", "--gpu-preset", "l4", "--dry-run"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "/content/rhythm_cache/etl" in train_dry.stdout
    assert "--gpu-preset l4" in train_dry.stdout
    assert "--auto-resume" in train_dry.stdout
    assert "--ckpt-mirror-dir" in train_dry.stdout
    assert "ml.eval_benchmark" in train_dry.stdout
    assert "ml.export_onnx" in train_dry.stdout

    # 2. Verify manifest.json skip & --force-etl behavior in real shell execution on KUPA raw excerpt
    drive_dir = tmp_path / "drive_work"
    etl_dir = drive_dir / "etl"
    run_kupa_etl(
        task1_files=[RAW_DIR / "kupa-task1-prefix.csv"],
        task2_files=[RAW_DIR / "kupa-task2-prefix.csv"],
        out_dir=etl_dir / "kupa",
    )
    env = dict(os.environ)
    env.update({
        "DRIVE_DIR": str(drive_dir),
        "DRIVE_ETL_DIR": str(etl_dir),
        "KUPA_T1": str(RAW_DIR / "kupa-task1-prefix.csv"),
        "KUPA_T2": str(RAW_DIR / "kupa-task2-prefix.csv"),
        "KUPA_META": str(RAW_DIR / "kupa-README.md"),
    })
    skip_proc = subprocess.run(
        ["bash", "ml/run_colab.sh", "--phase", "etl", "--datasets", "kupa", "--skip-download", "--dry-run"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Skipping kupa (manifest.json exists" in skip_proc.stdout

    force_proc = subprocess.run(
        ["bash", "ml/run_colab.sh", "--phase", "etl", "--datasets", "kupa", "--skip-download", "--force-etl", "--dry-run"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "ml.etl.build_kupa" in force_proc.stdout


def test_colab_notebook_valid_json_and_decoupled_phases():
    nb_path = ROOT / "ml" / "colab_train.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    joined = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "docs-typing-colab.zip" in joined
    assert "--phase etl" in joined
    assert "--phase train" in joined
    assert "--dry-run" in joined
    assert "rhythm_cache" in joined


def test_pack_colab_bundle_and_heuristic_bundle_parity(tmp_path: Path):
    bundle_zip = tmp_path / "docs-typing-colab.zip"
    summary = pack_colab_bundle(bundle_zip, root=ROOT)
    assert bundle_zip.exists()
    assert summary["file_count"] > 10

    with zipfile.ZipFile(bundle_zip, "r") as zf:
        names = set(zf.namelist())

    assert {
        "models/model_spec.json",
        "ml/run_colab.sh",
        "scripts/eval-heuristic.bundle.mjs",
        "ml/train.py",
    }.issubset(names)
    assert not any(
        n.startswith(("node_modules/", ".venv/", "data/_raw/", "ml/artifacts/"))
        for n in names
    )

    bundle_mjs = ROOT / "scripts" / "eval-heuristic.bundle.mjs"
    raw_mjs = ROOT / "scripts" / "eval-heuristic.mjs"
    assert bundle_mjs.exists()

    payload = json.dumps({
        "sequences": [
            {
                "steps": [
                    {"kind": "character", "character": "T", "ikiMs": 150, "dwellMs": 55, "before": "", "after": "T"},
                    {"kind": "character", "character": "e", "ikiMs": 140, "dwellMs": 55, "before": "T", "after": "Te"},
                    {"kind": "backspace", "ikiMs": 160, "dwellMs": 50, "before": "Te", "after": "T"},
                    {"kind": "enter", "ikiMs": 200, "dwellMs": 60, "before": "T", "after": "T\n"},
                ],
                "target_wpm": 70,
                "seed": 123,
            }
        ]
    })
    res_raw = subprocess.run(
        ["node", str(raw_mjs)],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    res_bundle = subprocess.run(
        ["node", str(bundle_mjs)],
        input=payload,
        text=True,
        capture_output=True,
        check=True,
    )
    assert res_raw.stdout == res_bundle.stdout
