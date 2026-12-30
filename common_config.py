"""
    Shared configuration for both PPO and DQN.
"""
ENV_NAME = "highway-v0"
SEEDS    = (42, 957, 110)
DENSITIES = (0.5, 1.0, 2.0)
PENALTIES = (-1, -5, -20)
N_EVAL_EPISODES = 50  # For testing