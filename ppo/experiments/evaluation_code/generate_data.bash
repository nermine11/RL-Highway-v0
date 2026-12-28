#!/bin/bash
#Generates logs using different seeds from Common_config.py
# Usage: ./generate_data.bash
# 8h

# Resolve paths relative to this script (assuming it lives in PPO/experiments/evaluation_code/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROOT_DIR="$(cd "$PPO_DIR/.." && pwd)"
cd "$PPO_DIR"

# Read SEEDS and ENV_NAME from root common_config.py
SEEDS=($(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(' '.join(map(str, common_config.SEEDS)))"))
ENV_NAME=$(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(common_config.ENV_NAME)")

OUT_DIR="$PPO_DIR/experiments/graph_data/$ENV_NAME"
MODEL_DIR="$PPO_DIR/models/ppo"

# Clear previous environment logs and PPO models, then recreate directories
rm -rf "$OUT_DIR"
rm -f "$MODEL_DIR"/*
mkdir -p "$OUT_DIR/ppo" "$MODEL_DIR"

# Store the seeds used for this run
: > "$OUT_DIR/seeds.txt"
for seed in "${SEEDS[@]}"; do
    echo "$seed" >> "$OUT_DIR/seeds.txt"
done

# Train standard PPO for each seed
for seed in "${SEEDS[@]}"; do
    echo "════ Training PPO (seed=$seed) ════"
    uv run main.py --mode train \
        --seed "$seed" \
        --save_actor_model_path "$MODEL_DIR/ppo_actor_seed_${seed}.pth" \
        --save_critic_model_path "$MODEL_DIR/ppo_critic_seed_${seed}.pth" \
        > "$OUT_DIR/ppo/seed_${seed}.txt" 2>&1
done

echo "Successfully generated all data. Logs: $OUT_DIR/ppo | Models: $MODEL_DIR"