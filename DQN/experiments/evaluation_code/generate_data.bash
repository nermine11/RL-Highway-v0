#!/usr/bin/env bash

#Generates logs using different seeds from Common_config.py
# Usage: ./generate_data.bash


# Resolve paths relative to this script:
# SCRIPT_DIR = .../DQN/experiments/evaluation_code
# DQN_DIR    = .../DQN
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DQN_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
GRAPH_DATA_DIR="$DQN_DIR/experiments/graph_data"
MODELS_DIR="$DQN_DIR/models"

# Run from DQN_DIR so `import Config` and `main.py` resolve correctly
cd "$DQN_DIR"

# Read seeds and ENV_NAME from Config.py
SEEDS=($(uv run python -c "import Config; print(' '.join(map(str, Config.SEEDS)))"))
env=$(uv run python -c "import Config; print(Config.ENV_NAME)")

# Create directories if missing
mkdir -p "$GRAPH_DATA_DIR/$env/dqn" "$MODELS_DIR/dqn"

# Clear DQN old data (leaves reward_tests/ untouched)
rm -rf "$GRAPH_DATA_DIR/$env/dqn/"*
rm -f "$MODELS_DIR/dqn/"*

# Store the seeds in graph_data
printf "%s\n" "${SEEDS[@]}" > "$GRAPH_DATA_DIR/$env/seeds.txt"

# Run DQN for each seed
for seed in "${SEEDS[@]}"; do
    echo "════ DQN seed=$seed ════"
    uv run main.py --mode train --seed "$seed" \
        --model_path "$MODELS_DIR/dqn/highway_dqn_seed_${seed}.pth" \
        2>&1 | tee "$GRAPH_DATA_DIR/$env/dqn/seed_${seed}.txt"
done
echo "Successfully generated all data. Stored in $GRAPH_DATA_DIR/$env/dqn"