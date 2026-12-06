"""Package minimal code bundle for Google Colab training without node_modules or large data."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

COLAB_BUNDLE_FILES: tuple[str, ...] = (
    "ml/__init__.py",
    "ml/requirements.txt",
    "ml/run_colab.sh",
    "ml/download_data.py",
    "ml/features.py",
    "ml/loss.py",
    "ml/model.py",
    "ml/sampler.py",
    "ml/train.py",
    "ml/eval_benchmark.py",
    "ml/export_onnx.py",
    "ml/etl/__init__.py",
    "ml/etl/common.py",
    "ml/etl/build_aalto.py",
    "ml/etl/build_klicke.py",
    "ml/etl/build_kupa.py",
    "models/model_spec.json",
    "scripts/eval-heuristic.bundle.mjs",
    "scripts/eval-heuristic.mjs",
    "src/rhythm.ts",
    "src/trajectory.ts",
    "src/rhythm-features.ts",
    "package.json",
)


def pack_colab_bundle(out_path: Path, root: Path = ROOT) -> dict[str, Any]:
    """Write minimal Colab code bundle zip containing only required Python/TS runtime files."""
    root_path = Path(root).resolve()
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    missing = [rel for rel in COLAB_BUNDLE_FILES if not (root_path / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required bundle file(s): {missing}")

    tmp_dest = dest.with_name(f".{dest.name}.tmp")
    try:
        with zipfile.ZipFile(tmp_dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for rel in COLAB_BUNDLE_FILES:
                src = root_path / rel
                zf.write(src, arcname=rel)
        tmp_dest.replace(dest)
    finally:
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)

    return {
        "out_path": str(dest),
        "file_count": len(COLAB_BUNDLE_FILES),
        "size_bytes": dest.stat().st_size,
        "files": list(COLAB_BUNDLE_FILES),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build minimal docs-typing-colab.zip bundle")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "ml" / "artifacts" / "docs-typing-colab.zip",
        help="Output zip path (default: ml/artifacts/docs-typing-colab.zip)",
    )
    args = parser.parse_args()
    summary = pack_colab_bundle(args.out, root=ROOT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
