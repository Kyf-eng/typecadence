"""Resumable dataset downloader and integrity validator for Aalto 136M, KLiCKe, and KUPA-KEYS."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

KUPA_COMMIT = "fa80c93fd9b9270e8b2bff473d7ce7a41478b0f0"
KLICKE_DRIVE_FOLDER_ID = "13Q02Mvj7T-T1OpZzkEqfHwqM7oI61lLR"
KLICKE_DRIVE_URL = f"https://drive.google.com/drive/folders/{KLICKE_DRIVE_FOLDER_ID}?usp=sharing"

AALTO_ZIP_URL = "https://userinterfaces.aalto.fi/136Mkeystrokes/data/Keystrokes.zip"
KUPA_BASE_URL = f"https://huggingface.co/datasets/ALTACambridge/KUPA-KEYS/resolve/{KUPA_COMMIT}"


class DownloadError(RuntimeError):
    """Raised when a dataset download fails or fails integrity validation."""


@dataclass(frozen=True)
class ArtifactSpec:
    dataset: str
    name: str
    url: str
    rel_path: str
    expected_size: int | None
    kind: str  # "zip" | "csv"
    required_csv_cols: tuple[str, ...] = ()
    required_zip_hint: str | None = None


def build_artifact_catalog(
    kupa_commit: str = KUPA_COMMIT,
    aalto_url: str = AALTO_ZIP_URL,
    kupa_base_url: str | None = None,
) -> dict[str, list[ArtifactSpec]]:
    kupa_root = kupa_base_url or f"https://huggingface.co/datasets/ALTACambridge/KUPA-KEYS/resolve/{kupa_commit}"
    return {
        "aalto": [
            ArtifactSpec(
                dataset="aalto",
                name="Keystrokes.zip",
                url=aalto_url,
                rel_path="aalto/Keystrokes.zip",
                expected_size=1_572_785_433,
                kind="zip",
                required_zip_hint="metadata_participants.txt",
            )
        ],
        "kupa": [
            ArtifactSpec(
                dataset="kupa",
                name="KUPA-KEYS-TASK-1.csv",
                url=f"{kupa_root}/KUPA-KEYS-TASK-1.csv",
                rel_path="kupa/KUPA-KEYS-TASK-1.csv",
                expected_size=650_128_431,
                kind="csv",
                required_csv_cols=("id", "time", "type", "key_code"),
            ),
            ArtifactSpec(
                dataset="kupa",
                name="KUPA-KEYS-TASK-2.csv",
                url=f"{kupa_root}/KUPA-KEYS-TASK-2.csv",
                rel_path="kupa/KUPA-KEYS-TASK-2.csv",
                expected_size=533_261_553,
                kind="csv",
                required_csv_cols=("id", "time", "type", "key_code"),
            ),
            ArtifactSpec(
                dataset="kupa",
                name="KUPA-KEYS-META.csv",
                url=f"{kupa_root}/KUPA-KEYS-META.csv",
                rel_path="kupa/KUPA-KEYS-META.csv",
                expected_size=None,
                kind="csv",
                required_csv_cols=("id", "layoutnow"),
            ),
        ],
        "klicke": [
            ArtifactSpec(
                dataset="klicke",
                name="WritingTask.zip",
                url=KLICKE_DRIVE_URL,
                rel_path="klicke/WritingTask.zip",
                expected_size=699_610_000,
                kind="zip",
                required_zip_hint=".csv",
            ),
            ArtifactSpec(
                dataset="klicke",
                name="TypingTests.zip",
                url=KLICKE_DRIVE_URL,
                rel_path="klicke/TypingTests.zip",
                expected_size=249_855_984,
                kind="zip",
                required_zip_hint="TYPING3_1",
            ),
        ],
    }


def parse_datasets_arg(raw_datasets: Sequence[str]) -> list[str]:
    ordered = ["aalto", "klicke", "kupa"]
    tokens: list[str] = []
    for item in raw_datasets:
        for part in item.split(","):
            tok = part.strip().lower()
            if tok:
                tokens.append(tok)
    if not tokens or "all" in tokens:
        return ordered
    invalid = [t for t in tokens if t not in ordered]
    if invalid:
        raise ValueError(f"Unknown dataset(s): {invalid}; valid choices: {ordered + ['all']}")
    return [d for d in ordered if d in set(tokens)]


def validate_artifact_file(
    path: Path,
    spec: ArtifactSpec,
    verify_zip_crc: bool = False,
) -> tuple[bool, str]:
    """Validate local artifact existence, exact byte size (when known), and container format."""
    if not path.exists() or not path.is_file():
        return False, "missing"

    size = path.stat().st_size
    if size == 0:
        return False, "empty file (0 bytes)"
    if spec.expected_size is not None and size != spec.expected_size:
        return False, f"size mismatch: got {size:,} bytes, expected {spec.expected_size:,} bytes"

    if spec.kind == "zip":
        try:
            with zipfile.ZipFile(path, "r") as zf:
                names = zf.namelist()
                if not names:
                    return False, "empty zip archive"
                if spec.required_zip_hint:
                    hint = spec.required_zip_hint.lower()
                    if not any(hint in n.lower() for n in names):
                        return False, f"zip missing expected member matching '{spec.required_zip_hint}'"
                if verify_zip_crc:
                    bad = zf.testzip()
                    if bad is not None:
                        return False, f"zip CRC check failed at member '{bad}'"
        except (zipfile.BadZipFile, OSError) as exc:
            return False, f"invalid zip archive: {exc}"
        return True, f"valid zip ({size:,} bytes)"

    if spec.kind == "csv":
        try:
            with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
                reader = csv.reader(fh)
                header = next(reader, None)
                if not header:
                    return False, "missing CSV header"
                if spec.required_csv_cols:
                    missing = [col for col in spec.required_csv_cols if col not in header]
                    if missing:
                        return False, f"CSV missing columns: {missing}"
                first_row = next(reader, None)
                if first_row is None:
                    return False, "CSV has header only (0 data rows)"
        except (OSError, csv.Error) as exc:
            return False, f"invalid CSV: {exc}"
        return True, f"valid csv ({size:,} bytes)"

    return True, f"valid ({size:,} bytes)"


def _atomic_promote(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, dst)


def download_http_with_resume(
    url: str,
    dest_path: Path,
    expected_size: int | None = None,
    timeout: float = 60.0,
    chunk_size: int = 1024 * 1024,
    user_agent: str = "rhythm-gpt-1m-downloader/1.0",
) -> dict[str, Any]:
    """Stream an HTTP(S) file to dest_path using .part temporary file and Range resume."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")

    existing_bytes = part_path.stat().st_size if part_path.exists() else 0
    if expected_size is not None and existing_bytes > expected_size:
        part_path.unlink(missing_ok=True)
        existing_bytes = 0
    if expected_size is not None and existing_bytes == expected_size:
        _atomic_promote(part_path, dest_path)
        return {"bytes_downloaded": 0, "total_bytes": existing_bytes, "resumed": True}

    headers = {"User-Agent": user_agent}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    req = urllib.request.Request(url, headers=headers)
    resumed = False
    mode = "wb"
    content_total: int | None = None

    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as err:
        if err.code == 416 and existing_bytes > 0:
            # Server rejected Range; either file is already complete or stale.
            if expected_size is not None and existing_bytes == expected_size:
                _atomic_promote(part_path, dest_path)
                return {"bytes_downloaded": 0, "total_bytes": existing_bytes, "resumed": True}
            part_path.unlink(missing_ok=True)
            existing_bytes = 0
            req = urllib.request.Request(url, headers={"User-Agent": user_agent})
            resp = urllib.request.urlopen(req, timeout=timeout)
        else:
            raise DownloadError(f"HTTP {err.code} downloading {url}: {err.reason}") from err
    except urllib.error.URLError as err:
        raise DownloadError(f"Network error downloading {url}: {err.reason}") from err

    with resp:
        status = getattr(resp, "status", resp.getcode())
        cl_header = resp.headers.get("Content-Length")
        cl_val = int(cl_header) if cl_header and cl_header.isdigit() else None

        if status == 206 and existing_bytes > 0:
            resumed = True
            mode = "ab"
            if cl_val is not None:
                content_total = existing_bytes + cl_val
        else:
            existing_bytes = 0
            mode = "wb"
            content_total = cl_val

        written_this_call = 0
        last_log_bytes = 0
        with open(part_path, mode) as out_fh:
            while True:
                buf = resp.read(chunk_size)
                if not buf:
                    break
                out_fh.write(buf)
                written_this_call += len(buf)
                if written_this_call - last_log_bytes >= 64 * 1024 * 1024:
                    total_now = existing_bytes + written_this_call
                    denom_str = (
                        f"/{(expected_size or content_total) / (1024 * 1024):.1f} MiB"
                        if (expected_size or content_total)
                        else ""
                    )
                    print(
                        f"[download] {dest_path.name}: {total_now / (1024 * 1024):.1f}{denom_str} MiB",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_log_bytes = written_this_call
            out_fh.flush()
            os.fsync(out_fh.fileno())

    final_size = part_path.stat().st_size
    target_expected = expected_size if expected_size is not None else content_total
    if target_expected is not None and final_size != target_expected:
        raise DownloadError(
            f"Incomplete download for {dest_path.name}: got {final_size:,} bytes, expected {target_expected:,} bytes "
            f"(partial kept at {part_path} for resume)"
        )

    _atomic_promote(part_path, dest_path)
    return {
        "bytes_downloaded": written_this_call,
        "total_bytes": final_size,
        "resumed": resumed,
    }


def _klicke_manual_guidance(klicke_dir: Path, reason: str) -> str:
    return (
        f"KLiCKe download could not complete ({reason}).\n"
        f"Google Drive public folders frequently rate-limit automated downloads.\n"
        f"Actionable workaround:\n"
        f"  1. Open {KLICKE_DRIVE_URL} in your browser.\n"
        f"  2. Download (or 'Add shortcut to Drive' -> copy to MyDrive) both files:\n"
        f"     - WritingTask.zip (699,610,000 bytes)\n"
        f"     - TypingTests.zip (249,855,984 bytes)\n"
        f"  3. Place them in: {klicke_dir}\n"
        f"     (or pass --klicke-source-dir /path/to/your/drive/klicke)\n"
        f"  4. Re-run `python3 -m ml.download_data` (validated files are skipped automatically)."
    )


def _sync_from_klicke_source_dir(
    specs: list[ArtifactSpec],
    out_dir: Path,
    source_dir: Path | None,
    verify_zip_crc: bool,
) -> None:
    if source_dir is None or not source_dir.exists():
        return
    for spec in specs:
        target = out_dir / spec.rel_path
        if target.exists():
            continue
        candidate = source_dir / spec.name
        if candidate.exists():
            ok, _ = validate_artifact_file(candidate, spec, verify_zip_crc=verify_zip_crc)
            if ok:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(candidate, target)


def _download_klicke_via_gdown(
    specs: list[ArtifactSpec],
    out_dir: Path,
    verify_zip_crc: bool,
) -> None:
    klicke_dir = out_dir / "klicke"
    klicke_dir.mkdir(parents=True, exist_ok=True)

    try:
        gdown = importlib.import_module("gdown")
    except ImportError as exc:
        raise DownloadError(_klicke_manual_guidance(klicke_dir, "python package 'gdown' is not installed")) from exc

    try:
        gdown.download_folder(
            url=KLICKE_DRIVE_URL,
            output=str(klicke_dir),
            quiet=False,
            use_cookies=False,
            remaining_ok=True,
        )
    except Exception as exc:
        raise DownloadError(_klicke_manual_guidance(klicke_dir, str(exc))) from exc

    # Relocate files if gdown nested them in a subfolder inside klicke_dir.
    for spec in specs:
        target = out_dir / spec.rel_path
        if not target.exists():
            matches = list(klicke_dir.rglob(spec.name))
            if matches:
                shutil.move(str(matches[0]), str(target))

    for spec in specs:
        target = out_dir / spec.rel_path
        ok, msg = validate_artifact_file(target, spec, verify_zip_crc=verify_zip_crc)
        if not ok:
            raise DownloadError(_klicke_manual_guidance(klicke_dir, f"{spec.name} validation failed: {msg}"))


def run_download(
    out_dir: Path,
    datasets: Sequence[str] = ("all",),
    dry_run: bool = False,
    force: bool = False,
    klicke_source_dir: Path | None = None,
    verify_zip_crc: bool = False,
    timeout: float = 60.0,
    catalog: dict[str, list[ArtifactSpec]] | None = None,
) -> dict[str, Any]:
    out_root = Path(out_dir)
    selected = parse_datasets_arg(datasets)
    art_catalog = catalog or build_artifact_catalog()

    plan_items: list[dict[str, Any]] = []
    if klicke_source_dir is not None and not dry_run and "klicke" in selected:
        _sync_from_klicke_source_dir(
            art_catalog["klicke"], out_root, Path(klicke_source_dir), verify_zip_crc=verify_zip_crc
        )

    for ds in selected:
        specs = art_catalog[ds]
        if ds == "klicke":
            pending_klicke: list[ArtifactSpec] = []
            for spec in specs:
                dest = out_root / spec.rel_path
                ok, reason = (
                    (False, "forced")
                    if force
                    else validate_artifact_file(dest, spec, verify_zip_crc=verify_zip_crc)
                )
                item = {
                    "dataset": ds,
                    "name": spec.name,
                    "url": spec.url,
                    "target_path": str(dest),
                    "expected_size": spec.expected_size,
                    "already_valid": ok,
                    "status": "skipped_valid" if ok else ("planned" if dry_run else "pending"),
                    "detail": reason,
                }
                plan_items.append(item)
                if not ok:
                    pending_klicke.append(spec)

            if not dry_run and pending_klicke:
                _download_klicke_via_gdown(specs, out_root, verify_zip_crc=verify_zip_crc)
                for item in plan_items:
                    if item["dataset"] == "klicke" and item["status"] == "pending":
                        dest = Path(item["target_path"])
                        item["status"] = "downloaded"
                        item["already_valid"] = True
                        item["detail"] = f"validated ({dest.stat().st_size:,} bytes)"
            continue

        for spec in specs:
            dest = out_root / spec.rel_path
            ok, reason = (
                (False, "forced")
                if force
                else validate_artifact_file(dest, spec, verify_zip_crc=verify_zip_crc)
            )
            item = {
                "dataset": ds,
                "name": spec.name,
                "url": spec.url,
                "target_path": str(dest),
                "expected_size": spec.expected_size,
                "already_valid": ok,
                "status": "skipped_valid" if ok else ("planned" if dry_run else "pending"),
                "detail": reason,
            }
            if not dry_run and not ok:
                dl_info = download_http_with_resume(
                    url=spec.url,
                    dest_path=dest,
                    expected_size=spec.expected_size,
                    timeout=timeout,
                )
                valid_after, msg_after = validate_artifact_file(dest, spec, verify_zip_crc=verify_zip_crc)
                if not valid_after:
                    raise DownloadError(f"Validation failed after downloading {dest}: {msg_after}")
                item["status"] = "resumed" if dl_info["resumed"] else "downloaded"
                item["already_valid"] = True
                item["detail"] = msg_after
                item["bytes_downloaded"] = dl_info["bytes_downloaded"]
            plan_items.append(item)

    return {
        "out_dir": str(out_root),
        "datasets": selected,
        "dry_run": dry_run,
        "kupa_commit": KUPA_COMMIT,
        "artifacts": plan_items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download & verify Aalto 136M, KLiCKe, and KUPA-KEYS datasets with resume support"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/full"), help="Root directory for downloaded datasets")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        help="Datasets to fetch: aalto, klicke, kupa, or all (supports space or comma separated)",
    )
    parser.add_argument("--klicke-source-dir", type=Path, default=None, help="Optional Drive dir containing pre-downloaded WritingTask.zip & TypingTests.zip")
    parser.add_argument("--dry-run", action="store_true", help="Print planned URLs and target paths without making network requests")
    parser.add_argument("--force", action="store_true", help="Re-download even if validated files already exist")
    parser.add_argument("--verify-zip-crc", action="store_true", help="Run full CRC testzip() verification on ZIP files")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--json", action="store_true", help="Print output as JSON")
    args = parser.parse_args()

    try:
        report = run_download(
            out_dir=args.out_dir,
            datasets=args.datasets,
            dry_run=args.dry_run,
            force=args.force,
            klicke_source_dir=args.klicke_source_dir,
            verify_zip_crc=args.verify_zip_crc,
            timeout=args.timeout,
        )
    except (DownloadError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        mode = "DRY-RUN" if report["dry_run"] else "COMPLETE"
        print(f"[{mode}] out_dir={report['out_dir']} datasets={report['datasets']} kupa_commit={report['kupa_commit']}")
        for art in report["artifacts"]:
            size_str = f"{art['expected_size']:,}B" if art["expected_size"] is not None else "unknown"
            print(
                f"  - [{art['status']}] {art['dataset']}/{art['name']} ({size_str}) "
                f"-> {art['target_path']} | url={art['url']} | {art['detail']}"
            )


if __name__ == "__main__":
    main()