#!/bin/bash
set -euo pipefail

# Resolve paths relative to this script (DDQN/experiments/evaluation_code/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DDQN_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROOT_DIR="$(cd "$DDQN_DIR/.." && pwd)"
cd "$DDQN_DIR"

N_EVAL_EPISODES=$(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(common_config.N_EVAL_EPISODES)")
OUT_DIR="$DDQN_DIR/experiments/graph_data/driving_tests"
MODEL_PATH="$DDQN_DIR/models/dqn/highway_dqn_seed_42.pth"

if [[ ! -f "$MODEL_PATH" ]]; then
    echo "Error: model not found at $MODEL_PATH" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"

echo "════ Testing $MODEL_PATH ($N_EVAL_EPISODES episodes) ════"
PYTHONPATH="$ROOT_DIR" uv run python main.py --mode test \
    --model "$MODEL_PATH" \
    --n_episodes "$N_EVAL_EPISODES" \
    > "$OUT_DIR/driving_tests.txt" 2>&1

echo "Done: logs in $OUT_DIR/driving_tests.txt"