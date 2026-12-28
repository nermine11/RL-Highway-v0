#!/bin/bash
# DQN hyperparameter sensitivity sweep 
# default seed 42
# 5h

# Resolve paths relative to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DQN_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$DQN_DIR"

env=$(uv run python -c "import Config; print(Config.ENV_NAME)")

TOTAL_EPISODES=1000          # shorter budget
EPS_DECAY=0.9995
LOG_FREQ=25                  # 40 log points for 1000 episodes

# Sweep values
LRS=(3e-4 1e-3 3e-3)
GAMMAS=(0.95 0.99 0.999)
EPS_DECAYS=(0.9995 0.9997)

OUT_DIR="$DQN_DIR/experiments/graph_data/param_sweep"
MODEL_DIR="$DQN_DIR/models/param_sweep"
mkdir -p "$OUT_DIR" "$MODEL_DIR"

echo "env=$env"
echo "total_episodes=$TOTAL_EPISODES  log_freq=$LOG_FREQ"
echo "LRS=${LRS[*]}"
echo "GAMMAS=${GAMMAS[*]}"
echo "EPS_DECAYS=${EPS_DECAYS[*]}"

# Learning rate
for lr in "${LRS[@]}"; do
    echo "lr=$lr"
    uv run main.py --mode train \
        --lr "$lr" \
        --eps_decay "$EPS_DECAY" \
        --total_episodes "$TOTAL_EPISODES" \
        --log_freq "$LOG_FREQ" \
        --model_path "$MODEL_DIR/lr_${lr}.pth" \
        > "$OUT_DIR/lr_${lr}.txt" 2>&1
done

# Gamma
for gamma in "${GAMMAS[@]}"; do
    echo "gamma=$gamma"
    uv run main.py --mode train \
        --gamma "$gamma" \
        --eps_decay "$EPS_DECAY" \
        --total_episodes "$TOTAL_EPISODES" \
        --log_freq "$LOG_FREQ" \
        --model_path "$MODEL_DIR/gamma_${gamma}.pth" \
        > "$OUT_DIR/gamma_${gamma}.txt" 2>&1
done

# Epsilon decay
for eps in "${EPS_DECAYS[@]}"; do
    echo "eps_decay=$eps"
    uv run main.py --mode train \
        --eps_decay "$eps" \
        --total_episodes "$TOTAL_EPISODES" \
        --log_freq "$LOG_FREQ" \
        --model_path "$MODEL_DIR/eps_${eps}.pth" \
        > "$OUT_DIR/eps_${eps}.txt" 2>&1
done

echo "Done — logs: $OUT_DIR | models: $MODEL_DIR"