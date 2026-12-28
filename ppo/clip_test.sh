#!/bin/bash
# Sweep PPO clip parameter on highway-v0 (PPO, single seed=42)

CLIPS=($(uv run python -c "import Config; print(' '.join(map(str, Config.CLIPS)))"))
SEED=42
env=$(uv run python -c "import Config; print(Config.ENV_NAME)")

echo "Env:   $env"
echo "Seed:  $SEED"
echo "Clips: ${CLIPS[@]}"

mkdir -p "./graphs/graph_data/clip_sweep"

for clip in "${CLIPS[@]}"; do
    echo "════ clip=$clip ════"
    uv run main.py --mode train --seed $SEED --clip $clip --no-save \
        > "./graphs/graph_data/clip_sweep/clip_${clip}.txt" 2>&1
done

echo "Done logs in graph_data/clip_sweep/"