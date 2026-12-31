"""
    evaluation/make_graph.py: plot PPO vs DDQN (and optionally Random baseline) learning curves

Usage:
    # PPO vs DDQN only
    uv run python make_graph.py

    # PPO vs DDQN vs Random baseline (curve over timesteps from saved logs)
    uv run python make_graph.py --test random
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent   # …/highway/evaluation
ROOT_DIR   = SCRIPT_DIR.parent                 # …/highway
RANDOM_DIR = ROOT_DIR / 'random_policy' / 'random_policy'

sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from extract import get_file_locations, extract_data


def _parse_random_log(log_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse (timesteps, returns) pairs from multi-line iteration log blocks."""
    xs, ys = [], []
    current_ret = None

    ret_pat = re.compile(r'Average Episodic Return:\s*([-+]?\d+(?:\.\d+)?)', re.IGNORECASE)
    ts_pat = re.compile(r'Timesteps So Far:\s*(\d+(?:\.\d+)?)', re.IGNORECASE)

    for line in log_path.read_text(encoding='utf-8').splitlines():
        rm = ret_pat.search(line)
        if rm:
            current_ret = float(rm.group(1))
            continue

        tm = ts_pat.search(line)
        if tm and current_ret is not None:
            xs.append(float(tm.group(1)))
            ys.append(current_ret)
            current_ret = None

    return np.array(xs, dtype=float), np.array(ys, dtype=float)


def load_random_curve(env_name: str, seeds) -> dict:
    """Load per-seed (timesteps, returns) curves and aggregate across seeds."""
    seed_curves = []

    for seed in seeds:
        log_path = RANDOM_DIR / f"{env_name}-random-{seed}.txt"
        if not log_path.exists():
            print(f"[warn] Missing random log: {log_path}")
            continue

        x, y = _parse_random_log(log_path)
        if len(x) == 0:
            print(f"[warn] No (timestep, return) pairs parsed from: {log_path}")
            continue

        order = np.argsort(x)
        seed_curves.append((x[order], y[order]))

    if not seed_curves:
        raise FileNotFoundError(
            f"No random policy curves could be loaded from {RANDOM_DIR} for seeds {seeds}."
        )

    # Align curves on a common timestep grid so different seed lengths still average cleanly
    x_min = max(c[0][0] for c in seed_curves)
    x_max = min(c[0][-1] for c in seed_curves)
    common_x = seed_curves[0][0]
    common_x = common_x[(common_x >= x_min) & (common_x <= x_max)]

    if len(common_x) == 0:
        common_x = np.linspace(x_min, x_max, 50)

    ys_interp = np.array([np.interp(common_x, x, y) for x, y in seed_curves])
    y_mean = np.mean(ys_interp, axis=0)
    y_std = np.std(ys_interp, axis=0)

    return {
        'x_mean': common_x,
        'y_mean': y_mean,
        'y_low': y_mean - y_std,
        'y_high': y_mean + y_std,
    }


def graph_data(paths, include_random: bool = False) -> None:
    for data in extract_data(paths):
        env   = data['env']
        seeds = data['seeds']
        ppo   = data['ppo']
        # Supports either 'ddqn' or 'dqn' key from extract.py
        ddqn  = data.get('ddqn') or data.get('dqn')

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

        # Random baseline: plotted as a curve over timesteps
        if include_random:
            rand = load_random_curve(env_name=env, seeds=seeds)
            plt.plot(rand['x_mean'], rand['y_mean'], '^--', color='gray',
                     alpha=0.85, label='Random')
            plt.fill_between(rand['x_mean'], rand['y_low'], rand['y_high'],
                             color='gray', alpha=0.25)
            title = f'{env}: PPO vs DDQN vs Random on seeds {seeds}'
        else:
            title = f'{env}: PPO vs DDQN on seeds {seeds}'

        plt.title(title)
        plt.xlabel('Total Timesteps So Far')
        plt.ylabel('Average Episodic Return')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Plot PPO vs DDQN (and optionally Random baseline) learning curves.'
    )
    parser.add_argument(
        '--test',
        choices=['random'],
        default=None,
        help='Pass "--test random" to load and plot the random baseline curve from saved logs.',
    )
    args = parser.parse_args()

    paths = get_file_locations()
    graph_data(paths, include_random=(args.test == 'random'))


if __name__ == '__main__':
    main()