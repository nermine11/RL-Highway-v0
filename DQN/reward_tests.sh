#!/bin/bash
# train and evaluate DQN at different collision penalties

PENALTIES=(-5 -20)
OUT_DIR="./graphs/graph_data/reward_tests"
MODEL_DIR="./models/reward_tests"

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
    echo "════ testing collision_reward=-1 ════"
uv run main.py --mode test \
    --model "./models/highway_dqn.pth" \
    > "$OUT_DIR/reward_test-1.txt" 2>&1

echo "Done :logs in $OUT_DIR"