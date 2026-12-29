"""
    Config.py: DQN configuration for highway-v0.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common_config import SEEDS, ENV_NAME

# Control flags
TRAIN = True
FINETUNE = False
SAVE_MODEL = True # Save the model after training
SAVE_VIDEO = False # Save the video of the training process

# Training hyperparameters
FINETUNE_TRIALS = 100 # valid only if FINETUNE is True

# Total training episodes
TOTAL_EPISODES = 3000     
MAX_TIMESTEPS = 100000     

# Set the following hyperparameters if FINETUNE is False
GAMMA = 0.99
BATCH_SIZE = 64
TARGET_UPDATE_FREQUENCY = 1000
LEARNING_RATE = 1e-3

# Replay buffer 
BUFFER_SIZE = 100_000                   # replay buffer capactiy

#Epsilon
EPSILON = 1.0                         
MIN_EPSILON = 0.01
EPSILON_DECAY = 0.9999

# Paths 
MODEL_PATH = "models/highway_dqn.pth"    
PARAMS_PATH = "models/highway_params.pkl"

# log iteration summary every N episodes
LOG_FREQ_EPISODES = 50       

