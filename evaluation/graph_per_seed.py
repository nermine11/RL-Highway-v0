"""
    graph_per_seed.py :plot per-seed learning curves for PPO or DQN on highway-v0.

    Usage:
        uv run graph_per_seed.py --ppo    # per-seed PPO curves
        uv run graph_per_seed.py --dqn    # per-seed DQN curves
"""
import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

from extract import get_file_locations, extract_ppo_data
from common_config import ENV_NAME


def seed_label(filename: str) -> str:
    """Extract '42' from '.../seed_42.txt'."""
    return os.path.basename(filename).replace('seed_', '').replace('.txt', '')


def plot_seeds(variant: str) -> None:
    """
    Plot per-seed learning curves for the given variant ('ppo' or 'dqn').
    Each seed → distinct color from tab10; mean = thick black dashed.
    """
    paths = get_file_locations()
    files = paths[ENV_NAME][variant]

    if not files:
        raise FileNotFoundError(f"No files found for variant '{variant}'")

    title = {'ppo': 'PPO', 'dqn': 'DQN'}[variant]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.get_cmap('tab10').colors

    all_y, all_x = [], []
    for i, fn in enumerate(files):
        x, y = extract_ppo_data(ENV_NAME, fn)
        if len(x) == 0:
            continue
        c = colors[i % len(colors)]
        ax.plot(x, y, color=c, alpha=0.85, linewidth=1.6,
                marker='o', markersize=5,
                label=f'seed {seed_label(fn)}')
        all_y.append(y)
        all_x.append(x)

    # Mean curve in black dashed
    if all_y:
        min_len = min(len(y) for y in all_y)
        Y = np.array([y[:min_len] for y in all_y])
        X = np.array([x[:min_len] for x in all_x])
        x_mean = X.mean(axis=0)
        y_mean = Y.mean(axis=0)
        ax.plot(x_mean, y_mean, color='black', linewidth=2.5,
                linestyle='--', label='mean')

    ax.set_title(f'highway-v0 {title} : per-seed learning curves')
    ax.set_xlabel('Timesteps So Far')
    ax.set_ylabel('Average Episodic Return')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize='small')
    plt.tight_layout()
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Plot per-seed learning curves for highway-v0 (PPO or DDQN)'
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--ppo', dest='variant', action='store_const',
                       const='ppo', help='Plot PPO per-seed curves')
    group.add_argument('--dqn', dest='variant', action='store_const',
                       const='dqn', help='Plot DDQN per-seed curves')
    args = parser.parse_args()

    plot_seeds(args.variant)


if __name__ == '__main__':
    main()