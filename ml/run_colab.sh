#!/usr/bin/env bash
set -euo pipefail

# Step 2 Colab decoupled pipeline runner:
#   --phase etl   : Run on free Colab CPU runtime. Downloads raw archives, streams ETL
#                   directly to persistent Google Drive shards, skipping datasets with
#                   existing manifest.json unless --force-etl is specified.
#   --phase train : Run on Colab A100 / H100 / L4 GPU runtime (BF16 + TF32). Copies shards
#                   from Drive to fast local SSD (/content/rhythm_cache), trains Stage 1 & 2
#                   with --auto-resume and live Drive checkpoint mirroring, evaluates KUPA/KLiCKe,
#                   and exports models/rhythm-1m.onnx (plus Drive backup).
#   --phase all   : Run etl followed by train.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PHASE="${PHASE:-all}"
FORCE_ETL="${FORCE_ETL:-0}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
DRY_RUN=0
GPU_PRESET="${GPU_PRESET:-auto}"
DATASETS="${DATASETS:-all}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase)
      PHASE="$2"
      shift 2
      ;;
    --phase=*)
      PHASE="${1#*=}"
      shift
      ;;
    --force-etl)
      FORCE_ETL=1
      shift
      ;;
    --skip-download)
      SKIP_DOWNLOAD=1
      shift
      ;;
    --gpu-preset)
      GPU_PRESET="$2"
      shift 2
      ;;
    --gpu-preset=*)
      GPU_PRESET="${1#*=}"
      shift
      ;;
    --datasets)
      DATASETS="$2"
      shift 2
      ;;
    --datasets=*)
      DATASETS="${1#*=}"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      sed -n '4,16p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

case "$PHASE" in
  etl|train|all) ;;
  *)
    echo "Invalid --phase '$PHASE' (expected: etl, train, or all)" >&2
    exit 1
    ;;
esac

case "$GPU_PRESET" in
  auto|a100|h100|l4) ;;
  *)
    echo "Invalid --gpu-preset '$GPU_PRESET' (expected: auto, a100, h100, or l4)" >&2
    exit 1
    ;;
esac

DRIVE_DIR="${DRIVE_DIR:-/content/drive/MyDrive/rhythm_work}"
RAW_DIR="${RAW_DIR:-$DRIVE_DIR/raw}"
DRIVE_ETL_DIR="${DRIVE_ETL_DIR:-$DRIVE_DIR/etl}"
DRIVE_CKPT_DIR="${DRIVE_CKPT_DIR:-$DRIVE_DIR/checkpoints}"
DRIVE_OUT_DIR="${DRIVE_OUT_DIR:-$DRIVE_DIR/artifacts}"
CACHE_DIR="${CACHE_DIR:-/content/rhythm_cache}"
KLICKE_SOURCE_DIR="${KLICKE_SOURCE_DIR:-}"

AALTO_ZIP="${AALTO_ZIP:-$RAW_DIR/aalto/Keystrokes.zip}"
AALTO_DIR="${AALTO_DIR:-}"
KLICKE_W_ZIP="${KLICKE_W_ZIP:-$RAW_DIR/klicke/WritingTask.zip}"
KLICKE_C_ZIP="${KLICKE_C_ZIP:-$RAW_DIR/klicke/TypingTests.zip}"
KLICKE_W="${KLICKE_W:-}"
KLICKE_C="${KLICKE_C:-}"
KUPA_T1="${KUPA_T1:-$RAW_DIR/kupa/KUPA-KEYS-TASK-1.csv}"
KUPA_T2="${KUPA_T2:-$RAW_DIR/kupa/KUPA-KEYS-TASK-2.csv}"
KUPA_META="${KUPA_META:-$RAW_DIR/kupa/KUPA-KEYS-META.csv}"

SAVE_EVERY_S1="${SAVE_EVERY_S1:-250}"
SAVE_EVERY_S2="${SAVE_EVERY_S2:-100}"
USE_COMPILE="${USE_COMPILE:-1}"

run_cmd() {
  if [[ "$DRY_RUN" == "1" ]]; then
    printf '[DRY-RUN]'
    local arg
    for arg in "$@"; do
      if [[ "$arg" == *[[:space:]\'\"]* || -z "$arg" ]]; then
        printf " '%s'" "${arg//\'/\'\\\'\'}"
      else
        printf ' %s' "$arg"
      fi
    done
    printf '\n'
  else
    "$@"
  fi
}

dataset_selected() {
  local target="$1"
  if [[ "$DATASETS" == "all" || ",$DATASETS," == *",$target,"* || " $DATASETS " == *" $target "* ]]; then
    return 0
  fi
  return 1
}

sync_dir_to_cache() {
  local src="$1"
  local dst="$2"
  local name="$3"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] sync $src -> $dst"
    return 0
  fi
  if [[ ! -f "$src/manifest.json" ]]; then
    echo "Missing ETL manifest: $src/manifest.json (run --phase etl first)" >&2
    exit 1
  fi
  if [[ -f "$dst/manifest.json" ]] && cmp -s "$src/manifest.json" "$dst/manifest.json"; then
    echo "[cache] $name shards already synced in $dst"
    return 0
  fi
  mkdir -p "$dst"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete "$src/" "$dst/"
  else
    rm -rf "$dst"
    mkdir -p "$(dirname "$dst")"
    cp -a "$src" "$dst"
  fi
  echo "[cache] Synced $name shards to $dst"
}

restore_ckpts_from_drive() {
  local stage_name="$1"
  local src="$DRIVE_CKPT_DIR/$stage_name"
  local dst="$CACHE_DIR/checkpoints/$stage_name"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] restore checkpoints if present: $src -> $dst"
    return 0
  fi
  mkdir -p "$dst"
  if [[ -d "$src" ]]; then
    for fname in latest.pt last.pt best.pt train_metrics.json; do
      if [[ -f "$src/$fname" && ! -f "$dst/$fname" ]]; then
        cp -a "$src/$fname" "$dst/$fname"
        echo "[resume] Restored $stage_name/$fname from Drive"
      fi
    done
  fi
}

phase_etl() {
  echo "=== [Phase ETL] CPU Runtime Streaming Download & ETL -> $DRIVE_ETL_DIR ==="
  run_cmd pip install -q -r ml/requirements.txt
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] pip install -q gdown || true"
  else
    pip install -q gdown || true
  fi

  if [[ "$SKIP_DOWNLOAD" != "1" ]]; then
    local dl_args=(python3 -m ml.download_data --out-dir "$RAW_DIR" --datasets "$DATASETS")
    if [[ -n "$KLICKE_SOURCE_DIR" ]]; then
      dl_args+=(--klicke-source-dir "$KLICKE_SOURCE_DIR")
    fi
    run_cmd "${dl_args[@]}"
  fi

  run_cmd mkdir -p "$DRIVE_ETL_DIR"

  if dataset_selected "aalto"; then
    local aalto_out="$DRIVE_ETL_DIR/aalto"
    if [[ "$FORCE_ETL" != "1" && -f "$aalto_out/manifest.json" ]]; then
      echo "[etl] Skipping aalto (manifest.json exists; pass --force-etl to rebuild)"
    else
      if [[ "$FORCE_ETL" == "1" ]]; then
        run_cmd rm -f "$aalto_out/manifest.json"
      fi
      if [[ -n "$AALTO_DIR" ]]; then
        run_cmd python3 -m ml.etl.build_aalto \
          --input-dir "$AALTO_DIR" \
          --out-dir "$aalto_out" \
          --max-len 128
      else
        local aalto_zip_src="$AALTO_ZIP"
        local staged_aalto_tmp=0
        if [[ "$DRY_RUN" != "1" && "$AALTO_ZIP" == /content/drive/* ]]; then
          echo "[etl] Staging $AALTO_ZIP -> /tmp/Keystrokes.zip for fast local zip streaming..."
          cp -f "$AALTO_ZIP" /tmp/Keystrokes.zip
          aalto_zip_src="/tmp/Keystrokes.zip"
          staged_aalto_tmp=1
        fi
        if [[ "$staged_aalto_tmp" == "1" ]]; then
          trap 'rm -f /tmp/Keystrokes.zip' RETURN
        fi
        run_cmd python3 -m ml.etl.build_aalto \
          --zip-file "$aalto_zip_src" \
          --out-dir "$aalto_out" \
          --max-len 128
        if [[ "$staged_aalto_tmp" == "1" ]]; then
          rm -f /tmp/Keystrokes.zip
          trap - RETURN
        fi
      fi
    fi
  fi

  if dataset_selected "klicke"; then
    local klicke_out="$DRIVE_ETL_DIR/klicke"
    if [[ "$FORCE_ETL" != "1" && -f "$klicke_out/manifest.json" ]]; then
      echo "[etl] Skipping klicke (manifest.json exists; pass --force-etl to rebuild)"
    else
      if [[ "$FORCE_ETL" == "1" ]]; then
        run_cmd rm -f "$klicke_out/manifest.json"
      fi
      if [[ -n "$KLICKE_W" && -n "$KLICKE_C" ]]; then
        run_cmd python3 -m ml.etl.build_klicke \
          --writing-dir "$KLICKE_W" \
          --copy-dir "$KLICKE_C" \
          --out-dir "$klicke_out" \
          --seq-len 256 \
          --stride 128
      else
        run_cmd python3 -m ml.etl.build_klicke \
          --writing-zip "$KLICKE_W_ZIP" \
          --copy-zip "$KLICKE_C_ZIP" \
          --out-dir "$klicke_out" \
          --seq-len 256 \
          --stride 128
      fi
    fi
  fi

  if dataset_selected "kupa"; then
    local kupa_out="$DRIVE_ETL_DIR/kupa"
    if [[ "$FORCE_ETL" != "1" && -f "$kupa_out/manifest.json" ]]; then
      echo "[etl] Skipping kupa (manifest.json exists; pass --force-etl to rebuild)"
    else
      if [[ "$FORCE_ETL" == "1" ]]; then
        run_cmd rm -f "$kupa_out/manifest.json"
      fi
      run_cmd python3 -m ml.etl.build_kupa \
        --task1-file "$KUPA_T1" \
        --task2-file "$KUPA_T2" \
        --meta-file "$KUPA_META" \
        --out-dir "$kupa_out"
    fi
  fi

  echo "=== [Phase ETL] Done! Shards persisted under $DRIVE_ETL_DIR ==="
}

phase_train() {
  echo "=== [Phase Train] A100/H100/L4 BF16 Training (cache=$CACHE_DIR, preset=$GPU_PRESET) ==="
  run_cmd pip install -q -r ml/requirements.txt
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] pip install -q onnxsim || true"
  else
    pip install -q onnxsim || true
  fi

  run_cmd mkdir -p "$CACHE_DIR/etl" "$CACHE_DIR/checkpoints" "$CACHE_DIR/eval" "$DRIVE_CKPT_DIR" "$DRIVE_OUT_DIR"

  sync_dir_to_cache "$DRIVE_ETL_DIR/aalto" "$CACHE_DIR/etl/aalto" "aalto"
  sync_dir_to_cache "$DRIVE_ETL_DIR/klicke" "$CACHE_DIR/etl/klicke" "klicke"
  sync_dir_to_cache "$DRIVE_ETL_DIR/kupa" "$CACHE_DIR/etl/kupa" "kupa"

  restore_ckpts_from_drive "stage1"
  restore_ckpts_from_drive "stage2"

  local compile_args=()
  if [[ "$USE_COMPILE" == "1" ]]; then
    compile_args+=(--compile)
  fi

  echo "[1/4] Stage 1 Pretraining (Aalto 136M, BF16+TF32, eff_batch=512, L=128, 3 Epochs)..."
  run_cmd python3 -m ml.train \
    --stage 1 \
    --aalto-dir "$CACHE_DIR/etl/aalto" \
    --out-dir "$CACHE_DIR/checkpoints/stage1" \
    --ckpt-mirror-dir "$DRIVE_CKPT_DIR/stage1" \
    --epochs 3 \
    --seq-len 128 \
    --gpu-preset "$GPU_PRESET" \
    --device auto \
    --precision bf16 \
    --save-every "$SAVE_EVERY_S1" \
    --auto-resume \
    "${compile_args[@]}"

  local s1_ckpt="$CACHE_DIR/checkpoints/stage1/best.pt"
  if [[ "$DRY_RUN" != "1" && ! -f "$s1_ckpt" ]]; then
    s1_ckpt="$CACHE_DIR/checkpoints/stage1/last.pt"
  fi

  echo "[2/4] Stage 2 Fine-tuning (70/15/15 replay, BF16+TF32, eff_batch=128, L=256, 8 Epochs)..."
  run_cmd python3 -m ml.train \
    --stage 2 \
    --aalto-dir "$CACHE_DIR/etl/aalto" \
    --klicke-dir "$CACHE_DIR/etl/klicke" \
    --init-ckpt "$s1_ckpt" \
    --out-dir "$CACHE_DIR/checkpoints/stage2" \
    --ckpt-mirror-dir "$DRIVE_CKPT_DIR/stage2" \
    --epochs 8 \
    --seq-len 256 \
    --early-stop \
    --patience 4 \
    --gpu-preset "$GPU_PRESET" \
    --device auto \
    --precision bf16 \
    --save-every "$SAVE_EVERY_S2" \
    --auto-resume

  local s2_ckpt="$CACHE_DIR/checkpoints/stage2/best.pt"
  if [[ "$DRY_RUN" != "1" && ! -f "$s2_ckpt" ]]; then
    s2_ckpt="$CACHE_DIR/checkpoints/stage2/last.pt"
  fi

  echo "[3/4] Evaluating KLiCKe Test + KUPA-KEYS vs HeuristicRhythmProvider..."
  local eval_extra_args=()
  if [[ "$DRY_RUN" == "1" || -f "$s1_ckpt" ]]; then
    eval_extra_args+=(--stage1-ckpt "$s1_ckpt")
  fi
  run_cmd python3 -m ml.eval_benchmark \
    --ckpt "$s2_ckpt" \
    ${eval_extra_args[@]+"${eval_extra_args[@]}"} \
    --klicke-dir "$CACHE_DIR/etl/klicke" \
    --kupa-dir "$CACHE_DIR/etl/kupa" \
    --out-dir "$CACHE_DIR/eval" \
    --device auto

  run_cmd mkdir -p "$DRIVE_OUT_DIR/eval"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY-RUN] copy $CACHE_DIR/eval -> $DRIVE_OUT_DIR/eval"
  else
    cp -a "$CACHE_DIR/eval/." "$DRIVE_OUT_DIR/eval/"
  fi

  echo "[4/4] Exporting production FP32 ONNX (opset=17) to models/rhythm-1m.onnx..."
  run_cmd python3 -m ml.export_onnx \
    --ckpt "$s2_ckpt" \
    --out "models/rhythm-1m.onnx" \
    --verify-steps 256

  run_cmd cp -f "models/rhythm-1m.onnx" "$DRIVE_OUT_DIR/rhythm-1m.onnx"
  echo "Done! Production artifact: models/rhythm-1m.onnx (backed up to $DRIVE_OUT_DIR/rhythm-1m.onnx)"
}

if [[ "$PHASE" == "etl" || "$PHASE" == "all" ]]; then
  phase_etl
fi

if [[ "$PHASE" == "train" || "$PHASE" == "all" ]]; then
  phase_train
fi
