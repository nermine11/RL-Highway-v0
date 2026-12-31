#!/bin/bash
# Usage:
#   ./driving_tests.sh              # default (-1)
#   ./driving_tests.sh   --reward -1  # collision_reward=-1
#   ./driving_tests.sh   --reward -5  # collision_reward=-5

set -euo pipefail

# Resolve paths relative to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DQN_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROOT_DIR="$(cd "$DQN_DIR/.." && pwd)"
PARENT_DIR="$(cd "$ROOT_DIR/.." && pwd)"
cd "$DQN_DIR"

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
OUT_DIR="$DQN_DIR/experiments/graph_data/driving_tests"
mkdir -p "$OUT_DIR"

if [[ "$REWARD" == "-1" ]]; then
    MODEL_PATH="$DQN_DIR/models/dqn/highway_dqn_seed_42.pth"
    OUT_FILE="$OUT_DIR/driving_test-1.txt"
else
    MODEL_PATH="$DQN_DIR/models/reward_tests/reward_${REWARD}.pth"
    OUT_FILE="$OUT_DIR/driving_test${REWARD}.txt"
fi

echo "════ Testing collision_reward=$REWARD ($N_EVAL_EPISODES episodes) ════"
uv run main.py --mode test \
    --model "$MODEL_PATH" \
    --n_episodes "$N_EVAL_EPISODES" \
    --collision_reward "$REWARD" \
    > "$OUT_FILE" 2>&1

echo "Done: logs in $OUT_FILE"