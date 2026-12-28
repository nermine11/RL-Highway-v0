#!/bin/bash
# density_eval.sh — evaluate an existing trained DQN at low/medium/high density

MODEL=./models/highway_dqn.pth
DENSITIES=(0.5 1.0 2.0)
N_EVAL_EPISODES=50
OUT_DIR="./graphs/graph_data/density_tests"

if [ ! -f "$MODEL" ]; then
    echo "Model not found: $MODEL"
    exit 1
fi

mkdir -p "$OUT_DIR"

for density in "${DENSITIES[@]}"; do
    echo "════ density=$density ════"
    uv run main.py --mode test \
        --model $MODEL \
        --n_episodes $N_EVAL_EPISODES \
        --density $density \
        > "$OUT_DIR/dqn_density_${density}.txt" 2>&1
done

echo "Done — logs in $OUT_DIR"