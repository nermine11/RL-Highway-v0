#!/usr/bin/env bash
# Trains PPO with different clips 
# 2h,40

# Resolve paths relative to this script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROOT_DIR="$(cd "$PPO_DIR/.." && pwd)"
cd "$PPO_DIR"

CLIPS=($(uv run python -c "import Config; print(' '.join(map(str, Config.CLIPS)))"))
ENV_NAME=$(PYTHONPATH="$ROOT_DIR" uv run python -c "import common_config; print(common_config.ENV_NAME)")

OUT_DIR="$PPO_DIR/experiments/graph_data/clip_sweep"
MODEL_DIR="$PPO_DIR/models/clip_sweep"

echo "Env:   $ENV_NAME"
echo "Clips: ${CLIPS[*]}"

mkdir -p "$OUT_DIR" "$MODEL_DIR"

for clip in "${CLIPS[@]}"; do
    echo "════ clip=$clip ════"
    uv run main.py --mode train \
        --clip "$clip" \
        --save \
        --save_actor_model_path "$MODEL_DIR/ppo_actor_clip_${clip}.pth" \
        --save_critic_model_path "$MODEL_DIR/ppo_critic_clip_${clip}.pth" \
        > "$OUT_DIR/clip_${clip}.txt" 2>&1
done

echo "Done: logs in $OUT_DIR | models in $MODEL_DIR"
