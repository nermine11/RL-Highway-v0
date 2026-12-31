# Reinforcement learning on a self driving car using PPO and DDQN

## Introduction

This project explores the application of Deep Reinforcement Learning in the context of autonomous driving, using the Gymnasium environment `highway-fast-v0`
The agents are trained using the `DDQN` algorithm and `PPO` algorithm.
The project includes training code along with evaluation and graphing.

## Environment

We utilize the [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) environment for this project. HighwayEnv is a highly configurable simulator for highway driving scenarios, providing realistic settings for testing various autonomous driving tasks. It supports multiple driving scenarios and offers a flexible API for integration with reinforcement learning frameworks.
The environment used for training and evaluating the agents is: **highway-fast-v0**: Simulates high-speed highway driving.

## Usage

This project uses [`uv`](https://docs.astral.sh/uv/) to manage the Python environment and run scripts.

First, create and activate a virtual environment:

```bash
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### Training & Data Generation

Run training from each algorithm's directory:

```bash
# DDQN
cd DDQN
uv run python main.py

# PPO
cd PPO
uv run python main.py
```
You can specify hyperparameters and additional options (check `arguments.py` in each folder).

### Experiment Scripts

* **DDQN** (`DDQN/experiments/evaluation_code/`):
  * `generate_data.bash` : runs the main DDQN training across multiple seeds (`42`, `110`, `957`) and saves the log files used for graphing.
  * `density_tests.sh` : evaluates DDQN under different traffic density settings (e.g., `0.5`, `1.0`, `2.0`).
  * `driving_tests.sh` : tests the trained DDQN agent's driving behavior and performance across test scenarios.
  * `params_tests.sh` : runs a hyperparameter sweep (learning rate, discount factor `gamma`, and epsilon decay) to compare their impact on performance.
  * `reward_tests.sh` : trains and evaluates DDQN with different reward/collision penalty configurations (e.g., `-1`, `-5`, `-20`).

* **PPO** (`PPO/experiments/evaluation_code/`):
  * `generate_data.bash` : runs the main PPO training across multiple seeds (`42`, `110`, `957`) and saves the log files used for graphing.
  * `clip_test.sh` : runs a sweep over different PPO clipping parameter values (e.g., `0.05`, `0.1`, `0.3`).
  * `density_tests.sh` : evaluates PPO under different traffic density settings (e.g., `0.5`, `1.0`, `2.0`).
  * `driving_tests.sh` : tests the trained PPO agent's driving behavior and performance across test scenarios.
  * `reward_tests.sh` : trains and evaluates PPO with different reward/collision penalty configurations (e.g., `-1`, `-5`, `-20`).

### Random Baseline

To run the random policy baseline:

```bash
cd random_policy
uv run python random_policy.py
```

### Evaluation & Graphing

To compare PPO and DDQN learning curves from the saved logs:

```bash
cd evaluation
uv run python make_graph.py
```

Other evaluation scripts are available in `evaluation/`:
* `computation_comparaison.py` : computational efficiency comparison
* `density.py` : traffic density tests
* `driving_tests.py` : driving behavior tests
* `graph_per_seed.py` : per-seed learning curves
* `rewards.py` : reward function tests

## Project Structure

```text
.
├── DDQN/              # DDQN model, replay buffer, trainer, optimizer, and experiments
├── PPO/               # PPO actor-critic networks, trainer, and experiments
├── evaluation/        # Plotting and comparison scripts
├── random_policy/     # Random baseline script and logs
└── common_config.py   # Shared environment configuration
```
## Driving videos

### Driving with DDQN 
https://github.com/user-attachments/assets/a25035f6-847e-40bb-b1d7-65f0709e0d8c

Looks very nice!

### Driving with PPO
https://github.com/user-attachments/assets/70d6c2c9-6aba-4df9-bd48-b7dd8333cdc9
