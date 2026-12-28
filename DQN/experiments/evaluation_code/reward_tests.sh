#!/bin/bash
# train and evaluate DQN at different collision penalties
# uses default seed 42
# 3h

#!/usr/bin/env bash
set -euo pipefail

# Resolve paths relative to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DQN_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROOT_DIR="$(cd "$DQN_DIR/.." && pwd)"
cd "$DQN_DIR"

PENALTIES=($(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(' '.join(map(str, common_config.PENALTIES)))"))
N_EVAL_EPISODES=$(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(common_config.N_EVAL_EPISODES)")
OUT_DIR="$DQN_DIR/experiments/graph_data/reward_tests"
MODEL_DIR="$DQN_DIR/models/reward_tests"

mkdir -p "$OUT_DIR" "$MODEL_DIR"

for pen in "${PENALTIES[@]}"; do
    echo "════ Training collision_reward=$pen ════"
    uv run main.py --mode train \
        --collision_reward "$pen" \
        --model_path "$MODEL_DIR/reward_${pen}.pth" \
        > "$OUT_DIR/reward_train${pen}.txt" 2>&1

    echo "════ Testing collision_reward=$pen ════"
    uv run main.py --mode test \
        --model "$MODEL_DIR/reward_${pen}.pth" \
        --n_episodes "$N_EVAL_EPISODES" \
        --collision_reward "$pen" \
        > "$OUT_DIR/reward_test${pen}.txt" 2>&1
done

# Already trained on collision_reward=-1 (default), so only run evaluation
echo "════ Testing collision_reward=-1 ════"
uv run main.py --mode test \
    --model "$DQN_DIR/models/dqn/highway_dqn_seed_42.pth" \
    --n_episodes "$N_EVAL_EPISODES" \
    > "$OUT_DIR/reward_test-1.txt" 2>&1

echo "Done — logs in $OUT_DIR"