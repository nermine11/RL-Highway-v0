# evaluation/compare_driving_tests.py
"""
Plot test evaluation metrics (MEAN SUMMARY) for DDQN and/or PPO.

Usage:
    # DDQN only
    uv run python evaluation/compare_driving_tests.py --ddqn

    # PPO only
    uv run python evaluation/compare_driving_tests.py --ppo

    # Both side by side
    uv run python evaluation/compare_driving_tests.py --ddqn --ppo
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

from common_config import ENV_NAME

METRICS = [
    'Mean Return',
    'Mean Length',
    'Mean Speed',
    'Mean Progress',
    'Percent Completed',
    'Collision Rate',
]

SOURCES = {
    'DDQN': ROOT_DIR / 'DDQN' / 'experiments' / 'graph_data' / 'driving_tests' / 'driving_tests.txt',
    'PPO':  ROOT_DIR / 'PPO'  / 'experiments' / 'graph_data' / 'driving_tests' / 'driving_tests.txt',
}

COLORS = {
    'DDQN': '#1f77b4',
    'PPO':  '#ff7f0e',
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


def plot_driving_tests(selected: list[str]) -> None:
    data: dict[str, dict[str, float]] = {}
    for algo in selected:
        path = SOURCES[algo]
        if not path.is_file():
            print(f"skip {algo}: {path} missing")
            continue
        vals = extract_mean(path)
        if not vals:
            print(f"skip {algo}: no MEAN SUMMARY found in {path}")
            continue
        data[algo] = vals

    if not data:
        print("No evaluation logs found to plot.")
        return

    algos = list(data.keys())
    x = np.arange(len(algos))
    bar_colors = [COLORS.get(a, '#2ca02c') for a in algos]

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    axes = axes.flatten()

    for ax, metric in zip(axes, METRICS):
        y = [data[a].get(metric, np.nan) for a in algos]
        bars = ax.bar(x, y, width=0.5, color=bar_colors, edgecolor='white')
        ax.bar_label(
            bars,
            labels=[f'{v:.2f}' if not np.isnan(v) else 'N/A' for v in y],
            padding=3,
            fontsize=9,
        )
        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels(algos)
        ax.grid(axis='y', alpha=0.3)

    title_label = ' vs '.join(algos)
    fig.suptitle(f'{title_label}; Test Evaluation ({ENV_NAME})', fontsize=14)
    plt.tight_layout()

    slug = '_vs_'.join(a.lower() for a in algos)
    out_path = SCRIPT_DIR / f'{slug}_driving_tests.png'
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Plot test evaluation metrics (MEAN SUMMARY) for DDQN and/or PPO.'
    )
    parser.add_argument('--ddqn', action='store_true', help='Include DDQN test results')
    parser.add_argument('--ppo', action='store_true', help='Include PPO test results')
    args = parser.parse_args()

    selected: list[str] = []
    if args.ddqn:
        selected.append('DDQN')
    if args.ppo:
        selected.append('PPO')
    if not selected:
        parser.error('Pass at least one flag: --ddqn and/or --ppo')

    plot_driving_tests(selected)


if __name__ == '__main__':
    main()