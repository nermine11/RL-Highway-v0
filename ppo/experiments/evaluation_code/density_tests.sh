#!/bin/bash
# Evaluate an existing trained DQN at low/medium/high density

# Evaluate an existing trained PPO actor at low/medium/high density
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PPO_DIR"

MODEL="$PPO_DIR/models/ppo/ppo_actor_seed_42.pth"
DENSITIES=(0.5 1.0 2.0)
N_EVAL_EPISODES=50
OUT_DIR="$PPO_DIR/experiments/graph_data/density_tests"

if [ ! -f "$MODEL" ]; then
    echo "Model not found: $MODEL"
    exit 1
fi

mkdir -p "$OUT_DIR"

for density in "${DENSITIES[@]}"; do
    echo "════ density=$density ════"
    uv run main.py --mode test \
        --actor_model "$MODEL" \
        --n_episodes "$N_EVAL_EPISODES" \
        --density "$density" \
        > "$OUT_DIR/ppo_density_${density}.txt" 2>&1
done

echo "Done; logs in $OUT_DIR"