#!/bin/bash

# read seeds from Config.py
SEEDS=($(uv run python -c "import Config; print(' '.join(map(str, Config.SEEDS)))"))

# read ENV_NAME from Config.py
env=$(uv run python -c "import Config; print(Config.ENV_NAME)")

# Create directories if missing
mkdir -p ./graphs/graph_data
mkdir -p models

# Clear DQN old data
rm -rf ./graphs/graph_data/$env/dqn/
rm -f ./models/dqn/*
mkdir -p ./graphs/graph_data/$env/dqn

# Store the seeds in graph_data
echo -n > ./graphs/graph_data/$env/seeds.txt
for seed in "${SEEDS[@]}"; do
    echo "$seed" >> ./graphs/graph_data/$env/seeds.txt
done

# Run DQN for each seed
for seed in "${SEEDS[@]}"; do
    echo "════ DQN seed=$seed ════"
    uv run main.py --mode train --seed $seed > "./graphs/graph_data/$env/dqn/seed_$seed.txt" 
done

echo "Successfully generated all data. The data are stored in graph_data directory. To generate graphs, run make_graph.py"