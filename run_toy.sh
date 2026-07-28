#!/usr/bin/env bash
set -euo pipefail

TASK="${1:-precip}"
EPOCHS="${EPOCHS:-3}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-0}"

if [[ "${TASK}" != "flight" && "${TASK}" != "precip" ]]; then
  echo "Usage: bash run_toy.sh [flight|precip]" >&2
  exit 2
fi

python scripts/training/train.py \
  --root data/toy \
  --task "${TASK}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --normalization-samples 192 \
  --output "outputs/${TASK}_toy.json" \
  --checkpoint-output "outputs/${TASK}_toy.pt"
