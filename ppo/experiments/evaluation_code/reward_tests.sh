#!/bin/bash
# train and evaluate DQN at different collision penalties
# uses default seed 42
# ~5h 20m for 2 x 100k timesteps

# Resolve paths relative to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROOT_DIR="$(cd "$PPO_DIR/.." && pwd)"
cd "$PPO_DIR"

PENALTIES=($(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(' '.join(map(str, common_config.PENALTIES)))"))
OUT_DIR="$PPO_DIR/experiments/graph_data/reward_tests"
MODEL_DIR="$PPO_DIR/models/reward_tests"

mkdir -p "$OUT_DIR" "$MODEL_DIR"

for pen in "${PENALTIES[@]}"; do
    echo "════ Training collision_reward=$pen ════"
    uv run main.py --mode train \
        --collision_reward "$pen" \
        --save_actor_model_path "$MODEL_DIR/ppo_actor_reward_${pen}.pth" \
        --save_critic_model_path "$MODEL_DIR/ppo_critic_reward_${pen}.pth" \
        > "$OUT_DIR/reward_train${pen}.txt" 2>&1

    echo "════ Testing collision_reward=$pen ════"
    uv run main.py --mode test \
        --actor_model "$MODEL_DIR/ppo_actor_reward_${pen}.pth" \
        --collision_reward "$pen" \
        > "$OUT_DIR/reward_test${pen}.txt" 2>&1
done

# Already trained on collision_reward=-1 (default), so only run evaluation
echo "════ Testing collision_reward=-1 ════"
uv run main.py --mode test \
    --actor_model "$PPO_DIR/models/ppo/ppo_actor_seed_42.pth" \
    > "$OUT_DIR/reward_test-1.txt" 2>&1

echo "Done: logs in $OUT_DIR"