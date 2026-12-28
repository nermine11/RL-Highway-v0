# evaluation/graph_density.py

"""
Usage: 
# DQN only
uv run python evaluation/graph_density.py --dqn

# PPO only
uv run python evaluation/graph_density.py --ppo

# Both side-by-side
uv run python evaluation/graph_density.py --dqn --ppo
"""


import argparse
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent   # …/highway/evaluation
ROOT_DIR   = SCRIPT_DIR.parent                 # …/highway
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from common_config import ENV_NAME

DENSITIES = [0.5, 1.0, 2.0]
METRICS = [
    'Mean Return',
    'Mean Length',
    'Mean Speed',
    'Mean Progress',
    'Percent Completed',
    'Collision Rate',
]

# Matches your repo layout: DQN/ and ppo/
ALGO_SOURCES = {
    'DQN': (ROOT_DIR / 'DQN' / 'graphs' / 'graph_data' / 'density_tests', 'dqn_density_{d}.txt'),
    'PPO': (ROOT_DIR / 'ppo' / 'graphs' / 'graph_data' / 'density_tests', 'ppo_density_{d}.txt'),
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


def load_algo_data(algo: str, densities=DENSITIES) -> dict[float, dict[str, float]]:
    base_dir, pattern = ALGO_SOURCES[algo]
    data = {}
    for d in densities:
        path = base_dir / pattern.format(d=d)
        if not path.is_file():
            print(f"skip: {path} missing")
            continue
        vals = extract_mean(path)
        if not vals:
            print(f"skip: {algo} density={d} : no MEAN SUMMARY in {path}")
            continue
        data[d] = vals
    return data


def plot_densities(algos: list[str], densities=DENSITIES) -> None:
    results = {algo: load_algo_data(algo, densities) for algo in algos}
    results = {algo: data for algo, data in results.items() if data}

    if not results:
        print("No data found to plot.")
        return

    active_algos = list(results.keys())
    colors = plt.cm.tab10.colors
    x = np.arange(len(densities))
    n_algos = len(active_algos)
    bar_width = 0.65 / n_algos

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
    axes = axes.flatten()

    for ax, metric in zip(axes, METRICS):
        if n_algos == 1:
            algo = active_algos[0]
            y = [results[algo].get(d, {}).get(metric, np.nan) for d in densities]
            bars = ax.bar(x, y, width=0.55, color=colors[:len(densities)], edgecolor='white')
            for bar, val in zip(bars, y):
                if not np.isnan(val):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                            f'{val:.2f}', ha='center', va='bottom', fontsize=9)
        else:
            for i, algo in enumerate(active_algos):
                y = [results[algo].get(d, {}).get(metric, np.nan) for d in densities]
                offset = (i - (n_algos - 1) / 2) * bar_width
                bars = ax.bar(x + offset, y, width=bar_width, color=colors[i],
                              label=algo, edgecolor='white')
                for bar, val in zip(bars, y):
                    if not np.isnan(val):
                        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                                f'{val:.2f}', ha='center', va='bottom', fontsize=8)

        ax.set_title(metric)
        ax.set_xticks(x)
        ax.set_xticklabels([f'd={d}' for d in densities])
        ax.set_xlabel('Traffic Density')
        ax.grid(axis='y', alpha=0.3)

    if n_algos > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=n_algos,
                   frameon=False, bbox_to_anchor=(0.5, 0.96))
        title = f"{' vs '.join(active_algos)} Density Evaluation; {ENV_NAME}"
        fig.suptitle(title, fontsize=14, y=0.995)
        plt.tight_layout(rect=[0, 0, 1, 0.93])
    else:
        fig.suptitle(f'{active_algos[0]} Density Evaluation; {ENV_NAME}', fontsize=14)
        plt.tight_layout()


    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Plot density evaluation metrics for DQN and/or PPO.')
    parser.add_argument('--dqn', action='store_true', help='Plot DQN density test logs')
    parser.add_argument('--ppo', action='store_true', help='Plot PPO density test logs')
    args = parser.parse_args()

    selected = []
    if args.dqn:
        selected.append('DQN')
    if args.ppo:
        selected.append('PPO')
    if not selected:
        parser.error('Pass at least one flag: --dqn and/or --ppo')

    plot_densities(selected)


if __name__ == '__main__':
    main()