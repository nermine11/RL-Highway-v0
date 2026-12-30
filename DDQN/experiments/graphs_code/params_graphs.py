"""
    Plot DQN hyperparameter sensitivity sweeps.
    Three separate figures: one for lr, one for gamma, one for eps_decay.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from typing import Optional

# Paths
SCRIPT_DIR      = Path(__file__).resolve().parent   # …/DDQN/experiments/graphs_code
EXPERIMENTS_DIR = SCRIPT_DIR.parent                 # …/DDQN/experiments
DQN_DIR         = EXPERIMENTS_DIR.parent            # …/DDQN
ROOT_DIR        = DQN_DIR.parent                    # …/highway
EVAL_DIR        = ROOT_DIR / 'evaluation'

# Put the folders on sys.path before importing them
sys.path.insert(0, str(ROOT_DIR))    # common_config.py
sys.path.insert(0, str(EVAL_DIR))    # evaluation/extract.py

from common_config import ENV_NAME
from extract import extract_ppo_data

SWEEP_DIR    = EXPERIMENTS_DIR / 'graph_data' / 'param_sweep'
DEFAULT_FILE = EXPERIMENTS_DIR / 'graph_data' / 'highway-v0' / 'dqn' / 'seed_42.txt'
SEED         = 42
COLORS       = plt.cm.tab10.colors


def extract_value(filename: str, prefix: str) -> str:
    """'lr_1e-4.txt' + prefix 'lr' → '1e-4' (also handles '_seed_42' if present)"""
    stem = filename.replace('.txt', '')
    s    = stem[len(prefix) + 1:]           # strip 'lr_'
    return s.split('_seed_')[0]


def plot_one_sweep(
    prefix: str,
    title: str,
    default_file: Optional[Path] = None,
    default_label: Optional[str] = None,
) -> None:
    """Plot one sweep, one curve per value, plus an optional default baseline."""
    files = sorted(
        SWEEP_DIR.glob(f"{prefix}_*.txt"),
        key=lambda f: float(extract_value(f.name, prefix)),    # numeric sort
    )
    if not files and default_file is None:
        print(f"skip: no files matching {prefix}_*.txt in {SWEEP_DIR}")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    max_x = None

    for i, f in enumerate(files):
        value = extract_value(f.name, prefix)
        x, y = extract_ppo_data(ENV_NAME, str(f))
        if not x:
            print(f"skip: {f.name} — no data")
            continue
        ax.plot(x, y, color=COLORS[i % len(COLORS)], linewidth=2, marker='o',
                markersize=4, label=f'{prefix}={value}')
        max_x = max(x) if max_x is None else max(max_x, max(x))

    # Plot the default seed-42 curve, trimmed to match the sweep length
    if default_file is not None:
        if default_file.exists():
            x, y = extract_ppo_data(ENV_NAME, str(default_file))
            if x:
                if max_x is not None:
                    trimmed = [(xi, yi) for xi, yi in zip(x, y) if xi <= max_x]
                    if trimmed:
                        x, y = zip(*trimmed)
                color = COLORS[len(files) % len(COLORS)]
                label = default_label or f'{prefix}=0.999 (default)'
                ax.plot(x, y, color=color, linewidth=2, marker='o',
                        markersize=4, label=label)
            else:
                print(f"skip: {default_file.name} — no data")
        else:
            print(f"skip: default file not found at {default_file}")

    ax.set_title(title)
    ax.set_xlabel('Timesteps So Far')
    ax.set_ylabel('Average Episodic Return')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def main() -> None:
    plot_one_sweep('lr',    f'DDQN learning-rate sweep; {ENV_NAME} (seed {SEED})')
    plot_one_sweep('gamma', f'DDQN gamma sweep; {ENV_NAME} (seed {SEED})')
    plot_one_sweep(
        'eps',
        f'DDQN epsilon-decay sweep; {ENV_NAME} (seed {SEED})',
        default_file=DEFAULT_FILE,
        default_label='eps=0.999 (default)',
    )


if __name__ == '__main__':
    main()