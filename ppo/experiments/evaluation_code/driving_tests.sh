#!/bin/bash
# Usage:
#   ./driving_tests.sh              # default (-1)
#   ./driving_tests.sh --reward -1  # collision_reward=-1
#   ./driving_tests.sh --reward -5  # collision_reward=-5

set -euo pipefail

# Resolve paths relative to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROOT_DIR="$(cd "$PPO_DIR/.." && pwd)"
cd "$PPO_DIR"

REWARD="-1"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --reward)
            REWARD="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1" >&2
            echo "Usage: $0 [--reward <val>]" >&2
            exit 1
            ;;
    esac
done

N_EVAL_EPISODES=$(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(common_config.N_EVAL_EPISODES)")
OUT_DIR="$PPO_DIR/experiments/graph_data/driving_tests"
mkdir -p "$OUT_DIR"

if [[ "$REWARD" == "-1" ]]; then
    ACTOR_PATH="$PPO_DIR/models/ppo/ppo_actor_seed_42.pth"
    CRITIC_PATH="$PPO_DIR/models/ppo/ppo_critic_seed_42.pth"
    OUT_FILE="$OUT_DIR/driving_tests-1.txt"
else
    ACTOR_PATH="$PPO_DIR/models/reward_tests/ppo_actor_reward_${REWARD}.pth"
    CRITIC_PATH="$PPO_DIR/models/reward_tests/ppo_critic_reward_${REWARD}.pth"
    OUT_FILE="$OUT_DIR/driving_tests${REWARD}.txt"
fi

echo "════ Testing PPO collision_reward=$REWARD ($N_EVAL_EPISODES episodes) ════"
uv run main.py --mode test \
    --actor_model "$ACTOR_PATH" \
    --critic_model "$CRITIC_PATH" \
    --n_episodes "$N_EVAL_EPISODES" \
    --collision_reward "$REWARD" \
    > "$OUT_FILE" 2>&1

echo "Done: logs in $OUT_FILE"