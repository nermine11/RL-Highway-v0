"""
    Central configuration constants for the PPO training pipeline.
"""
import sys
from pathlib import Path

# add parent folder (highway/) to sys.path so we can import common_config
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# import shared values from common_config
from common_config import SEEDS, ENV_NAME


# ─── Training run ───────────────────────────────────────────────
TOTAL_TIMESTEPS: int = 10_000


# ─── Clip test ─────────────────────────────────────────────
CLIPS: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5)

# ─── PPO hyperparameters ────────────────────────────────────────
TIMESTEPS_PER_BATCH: int = 1000
MAX_TIMESTEPS_PER_EPISODE: int = 1600
GAMMA: float = 0.95
N_UPDATES_PER_ITERATION: int = 5
LR: float = 0.005
CLIP: float = 0.2
SAVE_FREQ: int = 10
MAX_GRAD_NORM: float = 0.5
ENT_COEF: float = 0.0
NUM_MINIBATCHES: int = 10

# ─── Rendering / logging ────────────────────────────────────────
RENDER: bool = False
RENDER_EVERY_I: int = 10