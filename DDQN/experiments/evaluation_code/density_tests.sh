#!/bin/bash
# Evaluate an existing trained DQN at low/medium/high density

# Resolve paths relative to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DQN_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROOT_DIR="$(cd "$DQN_DIR/.." && pwd)"
PARENT_DIR="$(cd "$ROOT_DIR/.." && pwd)"
cd "$DQN_DIR"

MODEL="$DQN_DIR/models/dqn/highway_dqn_seed_42.pth"
DENSITIES=($(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(' '.join(map(str, common_config.DENSITIES)))"))
N_EVAL_EPISODES=$(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(common_config.N_EVAL_EPISODES)")
OUT_DIR="$DQN_DIR/experiments/graph_data/density_tests"

if [ ! -f "$MODEL" ]; then
    echo "Model not found: $MODEL"
    exit 1
fi

mkdir -p "$OUT_DIR"

for density in "${DENSITIES[@]}"; do
    echo "════ density=$density ════"
    PYTHONPATH="$PARENT_DIR:$ROOT_DIR" uv run main.py --mode test \
        --model "$MODEL" \
        --n_episodes "$N_EVAL_EPISODES" \
        --density "$density" \
        > "$OUT_DIR/dqn_density_${density}.txt" 2>&1
done

echo "Done; logs in $OUT_DIR"