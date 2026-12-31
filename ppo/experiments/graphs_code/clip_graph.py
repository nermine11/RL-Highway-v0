"""
    Compare PPO clip values: one curve per clip value for a single seed 42.
    Usage: uv run clip_graph.py
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent          # …/PPO/experiments/evaluation_code
EXPERIMENTS_DIR = SCRIPT_DIR.parent                   # …/PPO/experiments
PPO_DIR = EXPERIMENTS_DIR.parent                      # …/PPO
ROOT_DIR = PPO_DIR.parent                             # …/highway

sys.path.insert(0, str(PPO_DIR))
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / 'evaluation'))

import Config
from common_config import ENV_NAME
from extract import extract_ppo_data

SWEEP_DIR = EXPERIMENTS_DIR / 'graph_data' / 'clip_sweep'
DEFAULT_CLIP = 0.2
DEFAULT_PATH = EXPERIMENTS_DIR / 'graph_data' / ENV_NAME / 'ppo' / 'seed_42.txt'

print(f"clip_sweep dir: {SWEEP_DIR}")
print(f"default (0.2) log: {DEFAULT_PATH}")

# Map each clip value to its log path, keeping legend sorted
runs = {clip: SWEEP_DIR / f"clip_{clip}.txt" for clip in Config.CLIPS}
runs[DEFAULT_CLIP] = DEFAULT_PATH

fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.tab10.colors

for i, (clip, path) in enumerate(sorted(runs.items())):
    if not path.is_file():
        print(f"skip: {path} missing")
        continue

    x, y = extract_ppo_data(ENV_NAME, path)
    if not x:
        print(f"skip: clip={clip} : no data in {path}")
        continue

    label = f'clip={clip} (default)' if clip == DEFAULT_CLIP else f'clip={clip}'
    ax.plot(x, y, color=colors[i], linewidth=2, marker='o',
            markersize=4, label=label)

ax.set_xlabel('Timesteps So Far')
ax.set_ylabel('Average Episodic Return')
ax.set_title(f'PPO clip sweep; {ENV_NAME} (seed 42)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()