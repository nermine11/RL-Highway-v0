"""
    Plot DQN hyperparameter sensitivity sweeps.
    Three separate figures : one for lr, one for gamma, one for eps_decay.


"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

# Paths
SCRIPT_DIR = Path(__file__).resolve().parent          # …/DQN/graphs/graphs_code
GRAPHS_DIR = SCRIPT_DIR.parent                         # …/DQN/graphs
DQN_DIR    = GRAPHS_DIR.parent                         # …/DQN
ROOT_DIR   = DQN_DIR.parent                            # …/highway
EVAL_DIR   = ROOT_DIR / 'evaluation'

# put the folders on sys.path before importing them
sys.path.insert(0, str(ROOT_DIR))    # common_config.py
sys.path.insert(0, str(EVAL_DIR))    # evaluation/extract.py

from common_config import ENV_NAME
from extract import extract_ppo_data

SWEEP_DIR = GRAPHS_DIR / 'graph_data' / 'param_sweep'
SEED      = 42
COLORS    = plt.cm.tab10.colors


def extract_value(filename: str, prefix: str) -> str:
    """'lr_1e-4_seed_42.txt' + prefix 'lr' → '1e-4'"""
    stem = filename.replace('.txt', '')
    s    = stem[len(prefix) + 1:]           # strip 'lr_' → '1e-4_seed_42'
    return s.split('_seed_')[0]              # → '1e-4'


def plot_one_sweep(prefix: str, title: str) -> None:
    """Plot one sweep — one curve per value."""
    files = sorted(
        SWEEP_DIR.glob(f"{prefix}_*_seed_{SEED}.txt"),
        key=lambda f: float(extract_value(f.name, prefix)),    # numeric sort
    )
    if not files:
        print(f"skip: no files matching {prefix}_*_seed_{SEED}.txt in {SWEEP_DIR}")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, f in enumerate(files):
        value = extract_value(f.name, prefix)
        x, y = extract_ppo_data(ENV_NAME, str(f))
        if not x:
            print(f"skip: {f.name} — no data")
            continue
        ax.plot(x, y, color=COLORS[i], linewidth=2, marker='o',
                markersize=4, label=f'{prefix}={value}')

    ax.set_title(title)
    ax.set_xlabel('Timesteps So Far')
    ax.set_ylabel('Average Episodic Return')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main() -> None:
    plot_one_sweep('lr',    f'DQN learning-rate sweep; {ENV_NAME} (seed {SEED})')
    plot_one_sweep('gamma', f'DQN gamma sweep; {ENV_NAME} (seed {SEED})')
    plot_one_sweep('eps',   f'DQN epsilon-decay sweep; {ENV_NAME} (seed {SEED})')


if __name__ == '__main__':
    main()