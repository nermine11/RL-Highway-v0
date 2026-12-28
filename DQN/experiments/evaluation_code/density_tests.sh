#!/bin/bash
# Evaluate an existing trained DQN at low/medium/high density

# Resolve paths relative to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DQN_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$DQN_DIR"

MODEL="$DQN_DIR/models/dqn/highway_dqn_seed_42.pth"
DENSITIES=(0.5 1.0 2.0)
N_EVAL_EPISODES=50
OUT_DIR="$DQN_DIR/experiments/graph_data/density_tests"

if [ ! -f "$MODEL" ]; then
    echo "Model not found: $MODEL"
    exit 1
fi

mkdir -p "$OUT_DIR"

for density in "${DENSITIES[@]}"; do
    echo "════ density=$density ════"
    uv run main.py --mode test \
        --model "$MODEL" \
        --n_episodes "$N_EVAL_EPISODES" \
        --density "$density" \
        > "$OUT_DIR/dqn_density_${density}.txt" 2>&1
done

echo "Done; logs in $OUT_DIR"