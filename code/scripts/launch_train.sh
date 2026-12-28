#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT="${1:-main}"
SEED="${2:-7}"
FOLD="${3:-0}"
RUN_ROOT="${VIB_OUTPUT_ROOT:-runs}"
DATA_ROOT="${VIB_DATA_ROOT:-data}"

export VIB_DATA_ROOT="${DATA_ROOT}"
export VIB_OUTPUT_ROOT="${RUN_ROOT}"

if command -v torchrun >/dev/null 2>&1; then
  LAUNCHER=(torchrun --standalone --nnodes=1 --nproc-per-node="${NPROC_PER_NODE:-8}")
elif command -v srun >/dev/null 2>&1; then
  LAUNCHER=(srun --ntasks="${SLURM_NTASKS:-8}" --gpus-per-task=1)
else
  LAUNCHER=(python3 -m)
fi

"${LAUNCHER[@]}" vascuimmune_bionet.cli.stage1_self_supervision \
  --experiment "${EXPERIMENT}" --seed "${SEED}" --fold "${FOLD}" --output-root "${RUN_ROOT}"

"${LAUNCHER[@]}" vascuimmune_bionet.cli.stage2_alignment \
  --experiment "${EXPERIMENT}" --seed "${SEED}" --fold "${FOLD}" --output-root "${RUN_ROOT}"
