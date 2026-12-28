"""
    Compare PPO clip values : one curve per clip value for a single seed 42.
    Usage: uv run clip_graph.py
"""

import sys
from pathlib import Path
import os 
import matplotlib.pyplot as plt

# Paths relative to this file
SCRIPT_DIR  = Path(__file__).resolve().parent          # …/ppo/graphs/graphs_code
GRAPHS_DIR  = SCRIPT_DIR.parent                        # …/ppo/graphs
PPO_DIR     = GRAPHS_DIR.parent                        # …/ppo
ROOT_DIR    = PPO_DIR.parent                           # …/highway
EVAL_DIR    = ROOT_DIR / 'evaluation'

sys.path.insert(0, str(ROOT_DIR))    # common_config.py
sys.path.insert(0, str(PPO_DIR))     # ppo/Config.py
sys.path.insert(0, str(EVAL_DIR))    # evaluation/extract.py

import Config                
from common_config import ENV_NAME
from extract import extract_ppo_data

CLIPS    = Config.CLIPS
BASE_DIR = GRAPHS_DIR / 'graph_data' / 'clip_sweep'
print(f"clip_sweep dir: {BASE_DIR}")


fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.tab10.colors

for i, clip in enumerate(CLIPS):
    path = os.path.join(BASE_DIR, f"clip_{clip}.txt")    
    if not os.path.isfile(path):
        print(f"skip: {path} missing")
        continue

    x, y = extract_ppo_data('highway-v0', path)
    if not x:
        print(f"skip: clip={clip} : no data in the {path}")
        continue

    ax.plot(x, y, color=colors[i], linewidth=2, marker='o',
            markersize=4, label=f'clip={clip}')

ax.set_xlabel('Timesteps So Far')
ax.set_ylabel('Average Episodic Return')
ax.set_title('PPO clip sweep; highway-v0 (seed 42)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()