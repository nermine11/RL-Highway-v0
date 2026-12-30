"""
    graph_per_seed.py : plot per-seed learning curves for PPO or DDQN on highway-v0.

    Usage:
        uv run graph_per_seed.py --ppo          # all PPO seeds + mean
        uv run graph_per_seed.py --ddqn         # all DDQN seeds + mean
        uv run graph_per_seed.py --ddqn --42    # only seed 42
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


def plot_seeds(variant: str, selected_seed: str) -> None:
    """
    Plot per-seed learning curves for the given variant ('ppo' or 'ddqn').
    If selected_seed is provided, plot only that seed.
    Otherwise, plot each seed with a distinct color + thick black dashed mean.
    """
    paths = get_file_locations()
    files = paths[ENV_NAME][variant]

    if not files:
        raise FileNotFoundError(f"No files found for variant '{variant}'")

    if selected_seed is not None:
        files = [f for f in files if seed_label(f) == selected_seed]
        if not files:
            raise FileNotFoundError(
                f"No log file found for variant '{variant}' and seed '{selected_seed}'"
            )

    title = {'ppo': 'PPO', 'ddqn': 'DDQN'}[variant]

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

    # Mean curve in black dashed (only when plotting multiple seeds)
    if len(all_y) > 1:
        min_len = min(len(y) for y in all_y)
        Y = np.array([y[:min_len] for y in all_y])
        X = np.array([x[:min_len] for x in all_x])
        x_mean = X.mean(axis=0)
        y_mean = Y.mean(axis=0)
        ax.plot(x_mean, y_mean, color='black', linewidth=2.5,
                linestyle='--', label='mean')

    if selected_seed is not None:
        ax.set_title(f'highway-v0 {title} : seed {selected_seed} learning curve')
    else:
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
    group.add_argument('--ddqn', dest='variant', action='store_const',
                       const='ddqn', help='Plot DDQN per-seed curves')

    args, unknown = parser.parse_known_args()

    selected_seed = None
    for arg in unknown:
        if arg.startswith('--') and arg[2:].isdigit():
            if selected_seed is not None:
                parser.error('Please specify at most one seed flag (e.g. --42).')
            selected_seed = arg[2:]
        else:
            parser.error(f'Unrecognized argument: {arg}')

    plot_seeds(args.variant, selected_seed)


if __name__ == '__main__':
    main()