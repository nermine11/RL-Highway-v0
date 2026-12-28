#!/bin/bash

# This file generates data on the specified command line argument environments

# These are the specifications for generating data
NUM_SEEDS=5                            # Number of random seeds to test per environment
SEED_LOWER_BOUND=0                     # Lower bound of random seeds
SEED_UPPER_BOUND=1000                  # Upper bound of random seeds

# Generate random seeds
#SEEDS=($(gshuf -i $SEED_LOWER_BOUND-$SEED_UPPER_BOUND -n $NUM_SEEDS))
# read seeds from Config.py
SEEDS=($(uv run python -c "import Config; print(' '.join(map(str, Config.SEEDS)))"))

# read ENV_NAME from Config.py
env=$(uv run python -c "import Config; print(Config.ENV_NAME)")

# Create graph_data directory if missing
mkdir -p ./graphs/graph_data
mkdir -p models
mkdir -p models/ppo
mkdir -p models/ppo_optimized
# Iterate through all argument environments passed in

	# Create logging directory for specified environment
	# Note that we're clearing the environment directory first to only retain most recent run data.
	# If you have data in those env directories that you don't want to lose, move them elsewhere!!
	rm -rf ./graphs/graph_data/$env/
	rm -f ./models/ppo/*
	rm -f ./models/ppo_optimized/*
	mkdir -p ./graphs/graph_data/$env/ppo
	mkdir -p ./graphs/graph_data/$env/ppo_optimized

	# Store the seeds into our graph_data directory
	echo -n > ./graphs/graph_data/$env/seeds.txt
	for seed in "${SEEDS[@]}"; do
		echo "$seed" >> ./graphs/graph_data/$env/seeds.txt
	done

	for seed in "${SEEDS[@]}"; do
		uv run main.py --mode train --ppo_optim  --seed $seed > "./graphs/graph_data/$env/ppo_optimized/seed_$seed.txt"
		uv run main.py --mode train --seed $seed > "./graphs/graph_data/$env/ppo/seed_$seed.txt"
	
	done


# Done
echo "Successfully generated all data. The data are stored in graph_data directory. To generate graphs, run make_graph.py"
