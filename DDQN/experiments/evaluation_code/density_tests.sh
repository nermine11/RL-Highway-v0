#!/bin/bash
# Evaluate trained DQN models (default, -5, -20 rewards) at low/medium/high density

# Resolve paths relative to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DQN_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROOT_DIR="$(cd "$DQN_DIR/.." && pwd)"
PARENT_DIR="$(cd "$ROOT_DIR/.." && pwd)"
cd "$DQN_DIR"

DENSITIES=($(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(' '.join(map(str, common_config.DENSITIES)))"))
N_EVAL_EPISODES=$(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(common_config.N_EVAL_EPISODES)")
OUT_DIR="$DQN_DIR/experiments/graph_data/density_tests"

LABELS=("default" "r-5" "r-20")
MODELS=(
    "$DQN_DIR/models/reward_tests/reward_-5.pth"
    "$DQN_DIR/models/reward_tests/reward_-20.pth"
)

mkdir -p "$OUT_DIR"

for i in "${!LABELS[@]}"; do
    LABEL="${LABELS[$i]}"
    MODEL="${MODELS[$i]}"

    if [ ! -f "$MODEL" ]; then
        echo "Skipping $LABEL — model not found: $MODEL"
        continue
    fi

    echo "---- reward=$LABEL ($MODEL) -----"
    for density in "${DENSITIES[@]}"; do
        echo "════ [$LABEL] density=$density ════"
        PYTHONPATH="$PARENT_DIR:$ROOT_DIR" uv run main.py --mode test \
            --model "$MODEL" \
            --n_episodes "$N_EVAL_EPISODES" \
            --density "$density" \
            > "$OUT_DIR/dqn_density_${density}_reward_${LABEL}.txt" 2>&1
    done
done

echo "Done; logs in $OUT_DIR"