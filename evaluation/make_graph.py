"""
    evaluation/make_graph.py: plot PPO vs DDQN vs Random baseline learning curves
"""
import sys
from pathlib import Path
from typing import Optional

import gymnasium as gym
import highway_env
import matplotlib.pyplot as plt
import numpy as np
from gymnasium.wrappers import FlattenObservation

SCRIPT_DIR = Path(__file__).resolve().parent   # …/highway/evaluation
ROOT_DIR   = SCRIPT_DIR.parent                 # …/highway
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from extract import get_file_locations, extract_data

gym.register_envs(highway_env)


def eval_random(env_name: str = 'highway-v0', n_episodes: int = 50, seed: int = 12345) -> float:
    """Evaluate a uniform random policy and return its mean episodic return."""
    env = FlattenObservation(gym.make(env_name, render_mode=None))
    returns = []

    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        ep_return = 0.0

        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += float(reward)
            done = terminated or truncated

        returns.append(ep_return)

    env.close()
    mean_return = float(np.mean(returns))
    std_return = float(np.std(returns))
    print(f"Random policy ({n_episodes} episodes): mean return = {mean_return:.2f} ± {std_return:.2f}")
    return mean_return


def graph_data(paths, random_baseline: Optional[float] = None, n_random_episodes: int = 50) -> None:
    for data in extract_data(paths):
        env   = data['env']
        seeds = data['seeds']
        ppo   = data['ppo']
        # Supports either 'ddqn' or 'dqn' key from extract.py
        ddqn  = data.get('ddqn') or data.get('dqn')

        if random_baseline is None:
            random_baseline = eval_random(env_name=env, n_episodes=n_random_episodes)

        plt.figure(figsize=(10, 6))

        # PPO: green
        if ppo and ppo['x_mean']:
            plt.plot(ppo['x_mean'], ppo['y_mean'], 'go-', alpha=0.8, label='PPO')
            plt.fill_between(ppo['x_mean'], ppo['y_low'], ppo['y_high'],
                             color='g', alpha=0.3)

        # DDQN: red
        if ddqn and ddqn['x_mean']:
            plt.plot(ddqn['x_mean'], ddqn['y_mean'], 'rs-', alpha=0.8, label='DDQN')
            plt.fill_between(ddqn['x_mean'], ddqn['y_low'], ddqn['y_high'],
                             color='r', alpha=0.3)

        # Random baseline: dashed gray horizontal line
        plt.axhline(random_baseline, color='gray', linestyle='--', linewidth=1.8,
                    label=f'Random ({random_baseline:.2f})')

        plt.title(f'{env}: PPO vs DDQN vs Random on seeds {seeds}')
        plt.xlabel('Total Timesteps So Far')
        plt.ylabel('Average Episodic Return')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def main() -> None:
    paths = get_file_locations()
    # To skip re-running the random policy each time, pass random_baseline=<value>
    graph_data(paths)


if __name__ == '__main__':
    main()