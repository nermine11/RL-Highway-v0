#!/bin/bash
# train and evaluate DQN at different collision penalties
# uses default seed 42
# 3h

# Resolve paths relative to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DQN_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$DQN_DIR"

PENALTIES=(-5 -20)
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
        --collision_reward "$pen" \
        > "$OUT_DIR/reward_test${pen}.txt" 2>&1
done
# this is written separately since we already trained on reward -1 ( to gain time of training)
echo "════ Testing collision_reward=-1 ════"
uv run main.py --mode test \
    --model "$DQN_DIR/models/dqn/highway_dqn_seed_42.pth" \
    > "$OUT_DIR/reward_test-1.txt" 2>&1

echo "Done — logs in $OUT_DIR"