#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT="${1:-main}"
FOLD="${2:-0}"
RUN_ROOT="${VIB_OUTPUT_ROOT:-runs}"

export VIB_OUTPUT_ROOT="${RUN_ROOT}"

python3 -m vascuimmune_bionet.cli.evaluate \
  --experiment "${EXPERIMENT}" --fold "${FOLD}" --output-root "${RUN_ROOT}"

python3 -m vascuimmune_bionet.cli.ablate \
  --experiment "${EXPERIMENT}" --fold "${FOLD}" --output-root "${RUN_ROOT}"

python3 -m vascuimmune_bionet.cli.verify \
  --experiment "${EXPERIMENT}" --output-root "${RUN_ROOT}"
