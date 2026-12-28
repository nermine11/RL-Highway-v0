"""
    extract.py; locate and parse learning-curve log files for PPO and DQN.

    Lives in evaluation/, siblings: ppo/ and DQN/ folders.
        RL/highway/
        ├── evaluation/        ← this file
        ├── ppo/graphs/graph_data/highway-v0/ppo/
        └── DQN/graphs/graph_data/highway-v0/dqn/
"""
import os
import sys
from pathlib import Path
import numpy as np

# add highway/ to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common_config import ENV_NAME

def get_file_locations() -> dict:
    """
    Locate graph_data for PPO (ppo/) and DQN (dqn/)

    Returns:
        dict like {'highway-v0': {
            'seeds': path/to/seeds.txt,
            'ppo':   [seed_X.txt, …],
            'dqn':   [seed_X.txt, …],
        }}
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))          # …/evaluation

    ppo_data = os.path.abspath(os.path.join(script_dir, '..', 'ppo',  'graphs', 'graph_data', 'highway-v0'))
    dqn_data = os.path.abspath(os.path.join(script_dir, '..', 'DQN',  'graphs', 'graph_data', 'highway-v0'))
    print(f"PPO data path: {ppo_data}")
    print(f"DQN data path: {dqn_data}")

    env_data = {
        'seeds': os.path.join(ppo_data, 'seeds.txt'),
        'ppo':   [],
        'dqn':   [],
    }

    # PPO logs ; ppo/graphs/graph_data/highway-v0/ppo/seed_*.txt
    d = os.path.join(ppo_data, 'ppo')
    if os.path.isdir(d):
        env_data['ppo'] = sorted(
            os.path.join(d, f) for f in os.listdir(d) if f.endswith('.txt')
        )

    # DQN logs : DQN/graphs/graph_data/highway-v0/dqn/seed_*.txt
    d = os.path.join(dqn_data, 'dqn')
    if os.path.isdir(d):
        env_data['dqn'] = sorted(
            os.path.join(d, f) for f in os.listdir(d) if f.endswith('.txt')
        )

    return {ENV_NAME: env_data}


def extract_ppo_data(env: str, filename: str) -> tuple[list[int], list[float]]:
    """
    Extract (timesteps so far, average episodic return) pairs from a log file.
    Works for both PPO and DQN : same `_log_summary()` format.
    """
    x, y = [], []
    with open(filename, 'r') as f:
        for line in f:
            parts = [e.strip() for e in line.split(':')]
            if 'Average Episodic Return' in parts:
                y.append(float(parts[1]))
            if 'Timesteps So Far' in parts:
                x.append(int(parts[1]))
    return x, y


def calculate_lower_bounds(x_s, y_s):
    x_low, y_low = x_s[0], y_s[0]
    for xs, ys in zip(x_s[1:], y_s[1:]):
        x_low = [x if x < x_low[i] else x_low[i] for i, x in enumerate(xs)]
        y_low = [y if y < y_low[i] else y_low[i] for i, y in enumerate(ys)]
    return x_low, y_low


def calculate_upper_bounds(x_s, y_s):
    x_high, y_high = x_s[0], y_s[0]
    for xs, ys in zip(x_s[1:], y_s[1:]):
        x_high = [x if x > x_high[i] else x_high[i] for i, x in enumerate(xs)]
        y_high = [y if y > y_high[i] else y_high[i] for i, y in enumerate(ys)]
    return x_high, y_high


def calculate_means(x_s, y_s):
    """Mean across seeds — returns FLAT lists (also for a single seed)."""
    if len(x_s) == 1:
        return x_s[0], y_s[0]
    return list(np.mean(x_s, axis=0)), list(np.mean(y_s, axis=0))


def clip_data(x_s, y_s):
    """Clip all seeds to the shortest length so means/bounds align."""
    x_len_min = min(len(x) for x in x_s)
    y_len_min = min(len(y) for y in y_s)
    len_min = min(x_len_min, y_len_min)

    for i in range(len(x_s)):
        x_s[i] = x_s[i][:len_min]
    for i in range(len(y_s)):
        y_s[i] = y_s[i][:len_min]

    return x_s, y_s


def extract_data(paths):
    """Yield processed data dict for the (single) environment — PPO and DQN."""
    for env in paths:
        seeds = []
        with open(paths[env]['seeds'], 'r') as f:
            for l in f:
                if l.strip():
                    seeds.append(int(l))

        data = {
            'env': env,
            'seeds': seeds,
            'ppo': {
                'x_mean': [], 'x_low': [], 'x_high': [],
                'y_mean': [], 'y_low': [], 'y_high': []
            },
            'dqn': {
                'x_mean': [], 'x_low': [], 'x_high': [],
                'y_mean': [], 'y_low': [], 'y_high': []
            },
        }

        for variant in ('ppo', 'dqn'):
            x_s, y_s = [], []
            for filename in paths[env][variant]:
                x, y = extract_ppo_data(env, filename)
                if len(x) > 0:
                    x_s.append(x)
                    y_s.append(y)

            if not x_s:                      # variant has no data yet — skip
                continue

            x_s, y_s = clip_data(x_s, y_s)
            x_mean, y_mean = calculate_means(x_s, y_s)
            x_low, y_low   = calculate_lower_bounds(x_s, y_s)
            x_high, y_high = calculate_upper_bounds(x_s, y_s)

            data[variant]['x_mean'] = x_mean
            data[variant]['x_low']  = x_low
            data[variant]['x_high'] = x_high
            data[variant]['y_mean'] = y_mean
            data[variant]['y_low']  = y_low
            data[variant]['y_high'] = y_high

        yield data