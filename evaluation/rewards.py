# evaluation/rewards.py

"""
Plot reward-sweep learning curves (return vs. timesteps) and
evaluation test results (MEAN SUMMARY) for PPO and/or DDQN.

Usage:
    # PPO only
    uv run python rewards.py --ppo

    # DDQN only
    uv run python rewards.py --ddqn

    # Both (separate figures for each)
    uv run python rewards.py --ppo --ddqn
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent   # …/highway/evaluation
ROOT_DIR   = SCRIPT_DIR.parent                 # …/highway
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from common_config import ENV_NAME, PENALTIES
from extract import extract_ppo_data

DEFAULT_PENALTY = -1

METRICS = [
    'Mean Return',
    'Mean Length',
    'Mean Speed',
    'Mean Progress',
    'Percent Completed',
    'Collision Rate',
]

ALGO_SOURCES = {
    'PPO': {
        'dir': ROOT_DIR / 'PPO' / 'experiments' / 'graph_data' / 'reward_tests',
        'train_pattern': 'reward_train{p}.txt',
        'test_pattern':  'reward_test{p}.txt',
        'default_train': ROOT_DIR / 'PPO' / 'experiments' / 'graph_data' / ENV_NAME / 'ppo' / 'seed_42.txt',
    },
    'DDQN': {
        'dir': ROOT_DIR / 'DDQN' / 'experiments' / 'graph_data' / 'reward_tests',
        'train_pattern': 'reward_train{p}.txt',
        'test_pattern':  'reward_test{p}.txt',
        'default_train': ROOT_DIR / 'DDQN' / 'experiments' / 'graph_data' / ENV_NAME / 'dqn' / 'seed_42.txt',
    },
}


def extract_mean(filepath: Path) -> dict[str, float]:
    """Read summary metrics only from the MEAN SUMMARY block."""
    vals: dict[str, float] = {}
    in_summary = False
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if 'MEAN SUMMARY' in line:
                in_summary = True
                continue
            if not in_summary:
                continue
            for key in METRICS:
                if key in line and ':' in line:
                    raw = line.split(':', 1)[1].strip().split()[0].rstrip('%')
                    try:
                        vals[key] = float(raw)
                    except ValueError:
                        pass
    return vals


def plot_algo_rewards(algo: str, penalties=PENALTIES) -> None:
    cfg = ALGO_SOURCES[algo]
    base_dir: Path = cfg['dir']
    default_train: Path = cfg['default_train']
    colors = plt.cm.tab10.colors

    # 1. Learning curves (Average Episodic Return vs. Timesteps So Far)
    train_data = {}
    max_sweep_x = None

    for p in penalties:
        train_path = base_dir / cfg['train_pattern'].format(p=p)
        is_default_fallback = False

        if not train_path.is_file():
            if p == DEFAULT_PENALTY and default_train.is_file():
                train_path = default_train
                is_default_fallback = True
            else:
                print(f"skip train: {train_path} missing")
                continue

        x, y = extract_ppo_data(ENV_NAME, str(train_path))
        if len(x) == 0:
            print(f"skip train: {algo} penalty={p} : no learning-curve data in {train_path}")
            continue

        train_data[p] = (x, y, is_default_fallback)
        if not is_default_fallback:
            max_sweep_x = max(x) if max_sweep_x is None else max(max_sweep_x, max(x))

    if train_data:
        fig_lc, ax_lc = plt.subplots(figsize=(10, 6))
        for i, (p, (x, y, is_default_fallback)) in enumerate(train_data.items()):
            # Trim the default seed-42 curve to match the reward sweep length
            if is_default_fallback and max_sweep_x is not None:
                trimmed = [(xi, yi) for xi, yi in zip(x, y) if xi <= max_sweep_x]
                if trimmed:
                    x, y = zip(*trimmed)

            label = f'collision_reward={p} (default)' if p == DEFAULT_PENALTY else f'collision_reward={p}'
            ax_lc.plot(
                x, y,
                color=colors[i % len(colors)],
                marker='o', markersize=4, linewidth=1.8, alpha=0.85,
                label=label,
            )
        ax_lc.set_title(f'{algo} Reward Sweep; Learning Curves ({ENV_NAME})')
        ax_lc.set_xlabel('Timesteps So Far')
        ax_lc.set_ylabel('Average Episodic Return')
        ax_lc.grid(True, alpha=0.3)
        ax_lc.legend(loc='best', fontsize='small')
        plt.tight_layout()
    else:
        print(f"No training logs found for {algo} in {base_dir}")

    # 2. Evaluation test results (MEAN SUMMARY bar charts)
    test_data = {}
    for p in penalties:
        test_path = base_dir / cfg['test_pattern'].format(p=p)
        if not test_path.is_file():
            print(f"skip test: {test_path} missing")
            continue
        vals = extract_mean(test_path)
        if not vals:
            print(f"skip test: {algo} penalty={p} : no MEAN SUMMARY in {test_path}")
            continue
        test_data[p] = vals

    if test_data:
        active_penalties = list(test_data.keys())
        x = np.arange(len(active_penalties))

        fig_ev, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
        axes = axes.flatten()

        for ax, metric in zip(axes, METRICS):
            y = [test_data[p].get(metric, np.nan) for p in active_penalties]
            bars = ax.bar(x, y, width=0.55, color=colors[:len(active_penalties)], edgecolor='white')
            for bar, val in zip(bars, y):
                if not np.isnan(val):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        f'{val:.2f}',
                        ha='center', va='bottom', fontsize=9,
                    )
            ax.set_title(metric)
            ax.set_xticks(x)
            ax.set_xticklabels([f'r={p}' for p in active_penalties])
            ax.set_xlabel('Collision Penalty')
            ax.grid(axis='y', alpha=0.3)

        fig_ev.suptitle(f'{algo} Reward Sweep; Test Evaluation ({ENV_NAME})', fontsize=14)
        plt.tight_layout()
    else:
        print(f"No test evaluation logs found for {algo} in {base_dir}")

    if train_data or test_data:
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Plot reward sweep learning curves and test metrics for PPO and/or DDQN.'
    )
    parser.add_argument('--ppo', action='store_true', help='Plot PPO reward sweep')
    parser.add_argument('--ddqn', action='store_true', help='Plot DDQN reward sweep')
    args = parser.parse_args()

    selected = []
    if args.ppo:
        selected.append('PPO')
    if args.ddqn:
        selected.append('DDQN')
    if not selected:
        parser.error('Pass at least one flag: --ppo and/or --ddqn')

    for algo in selected:
        plot_algo_rewards(algo)


if __name__ == '__main__':
    main()