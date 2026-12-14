#!/bin/sh
set -eu

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$PROJECT_ROOT"

PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/bin/python}"
"$PYTHON_BIN" scripts/80_build_semantic_planner_training_data.py

export MLX_MPI_LIBNAME=/nonexistent
data/local_llm_venv/bin/mlx_lm.lora \
  --config configs/semantic_planner_lora.yaml
