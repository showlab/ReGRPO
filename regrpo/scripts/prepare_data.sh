#!/usr/bin/env bash
# ReGRPO: Reflection-Augmented Policy Optimization for Tool-Using Agents
# Copyright (c) 2026 Binjie Zhang (Show Lab, National University of Singapore)
# Licensed under the MIT License.
# This code references MAT-Agent (https://mat-agent.github.io/).
#
# Download the released Reflection-of-Thought (RoT) training corpus and the
# clean MAT-Agent / MM-Traj trajectories, then audit RoT data integrity.
set -euo pipefail

HF_DATASET_REPO="${HF_DATASET_REPO:-Benjaminzzz/ReGRPO-RoT}"
DATA_DIR="${DATA_DIR:-dataset}"
SKIP_MAT="${SKIP_MAT:-0}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--help]

Download ReGRPO training corpora from Hugging Face and verify RoT integrity.

Environment variables:
  HF_DATASET_REPO   Hugging Face dataset repo for RoT data (default: Benjaminzzz/ReGRPO-RoT)
  DATA_DIR          Destination directory for datasets      (default: dataset)
  SKIP_MAT          Set to 1 to skip downloading mat_train.json from PengxiangLi/MAT (default: 0)

Examples:
  bash regrpo/scripts/prepare_data.sh
  SKIP_MAT=1 DATA_DIR=./my_data bash regrpo/scripts/prepare_data.sh
EOF
}

for arg in "$@"; do
  case "$arg" in
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      usage >&2
      exit 2
      ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
mkdir -p "$DATA_DIR"

download_hf_file() {
  local repo_id="$1"
  local filename="$2"
  local local_dir="$3"

  if command -v hf >/dev/null 2>&1 && hf download --help >/dev/null 2>&1; then
    hf download "$repo_id" "$filename" --repo-type dataset --local-dir "$local_dir"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo_id" "$filename" --repo-type dataset --local-dir "$local_dir"
  elif python3 -c "import huggingface_hub" >/dev/null 2>&1; then
    python3 - "$repo_id" "$filename" "$local_dir" <<'PY'
import sys
from huggingface_hub import hf_hub_download

repo_id, filename, local_dir = sys.argv[1], sys.argv[2], sys.argv[3]
hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    repo_type="dataset",
    local_dir=local_dir,
)
PY
  else
    echo "Error: neither 'hf', 'huggingface-cli', nor Python package 'huggingface_hub' is available." >&2
    echo "Install with: pip install -U huggingface_hub" >&2
    exit 1
  fi
}

echo "[1/3] Downloading rot_train_clean.json from $HF_DATASET_REPO -> $DATA_DIR/rot_train_clean.json"
download_hf_file "$HF_DATASET_REPO" "rot_train_clean.json" "$DATA_DIR"

if [ ! -e "$DATA_DIR/rot_train.json" ] && [ ! -L "$DATA_DIR/rot_train.json" ]; then
  ln -s rot_train_clean.json "$DATA_DIR/rot_train.json"
  echo "Created symlink: $DATA_DIR/rot_train.json -> rot_train_clean.json"
fi

if [ "$SKIP_MAT" != "1" ]; then
  echo "[2/3] Downloading mat_train.json from PengxiangLi/MAT -> $DATA_DIR/mat_train.json"
  download_hf_file "PengxiangLi/MAT" "mat_train.json" "$DATA_DIR"
else
  echo "[2/3] Skipping mat_train.json download (SKIP_MAT=1)"
fi

echo "[3/3] Verifying RoT corpus integrity..."
PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  python3 -m regrpo.data.verify_rot --path "$DATA_DIR/rot_train_clean.json"

cat <<EOF

Data preparation complete.

Next steps:
  1. Convert RoT + clean trajectories into Qwen-VL SFT format (vision path):
       python3 -m regrpo.sft.convert_qwen_vl \\
         --rot   $DATA_DIR/rot_train.json \\
         --clean $DATA_DIR/mat_train.json \\
         --clean-ratio 0.5 \\
         --out   $DATA_DIR/qwen_vl_train.json
  2. (Optional, multimodal vision training) Download and link third-party image
     pools (SAM, COCO, LLaVA, ChartQA, TextVQA, etc.) as described in DATASET.md.
EOF
