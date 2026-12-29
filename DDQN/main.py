"""
    DDQN training & evaluation on highway-v0.
"""
import os
import sys
import highway_env 
import gymnasium as gym
import numpy as np
import torch
import torch.optim as optim
from gymnasium.wrappers import FlattenObservation

from arguments import get_args
from highway.DDQN.DDQN_model import DDQN
from highway.DDQN.DDQN_trainer import DDQNTrainer
from Replay_buffer import ReplayBuffer

import Config
from eval_policy import eval_policy


def train(args, env) -> None:
    """
    Train DDQN on highway-v0.

    Builds: main network, target network (copy of main), replay buffer,
    Adam optimizer, DDQN trainer, then calls trainer.train(num_episodes).

    Parameters:
        args (argparse.Namespace): parsed CLI args (uses --seed if present)
        env (gym.Env): the flattened highway-v0 environment (obs (25,), act 5)

    Returns:
        None
    """
    print(f"Training DDQN", flush=True)

    state_dim  = env.observation_space.shape[0]   # 25
    action_dim = env.action_space.n               # 5

    main_network   = DDQN(state_dim, action_dim)
    target_network = DDQN(state_dim, action_dim)

    #Load checkpoint if provided, else train from scratch 
    if args.model != '':
        print(f"Loading in {args.model}...", flush=True)
        main_network.load_state_dict(torch.load(args.model))
        print(f"Successfully loaded.", flush=True)
    else:
        print(f"Training from scratch.", flush=True)

    target_network.load_state_dict(main_network.state_dict()) # Copy the weights from the main network to the target network
    target_network.eval()                                     # Sets the target network to evaluation mode, This ensures that certain layers (like dropout and batch normalization) behave appropriately during inference.
    replay_buffer = ReplayBuffer(Config.BUFFER_SIZE)  # Initialize the replay buffer with capactiy to store DDQN_BUFFER_SIZE experiences
    
    lr             = args.lr             if args.lr             is not None else Config.LEARNING_RATE
    gamma          = args.gamma          if args.gamma          is not None else Config.GAMMA
    eps_decay      = args.eps_decay      if args.eps_decay      is not None else Config.EPSILON_DECAY
    total_episodes = args.total_episodes if args.total_episodes is not None else Config.TOTAL_EPISODES
    log_freq       = args.log_freq       if args.log_freq       is not None else Config.LOG_FREQ_EPISODES
    model_path     = args.model_path       if args.model_path   is not None else Config.MODEL_PATH

    optimizer = optim.Adam(main_network.parameters(), lr=lr)  # Adam optimizer with the learning rate from the best hyperparameters
    trainer = DDQNTrainer(
        env=env,
        main_network=main_network,
        target_network=target_network,
        optimizer=optimizer,
        replay_buffer=replay_buffer,
        gamma=gamma,
        batch_size=Config.BATCH_SIZE,
        target_update_frequency=Config.TARGET_UPDATE_FREQUENCY,
        epsilon=Config.EPSILON,
        eps_decay = eps_decay,
        log_freq = log_freq,
        model_path = model_path

    )
    trainer.train(num_episodes=total_episodes, save=args.save)


def test(args, env, render:bool) -> None:
    """
    Evaluate a trained DDQN policy on highway-v0.
    Deterministic action = argmax of Q-values 
    Parameters:
        args (argparse.Namespace)
        env (gym.Env):  highway-v0 environment
    """
    model_path = args.model or Config.MODEL_PATH
    # If the  model is not specified, then exit
    if not os.path.isfile(model_path):
        print(f"Error: model file not found: {model_path}")
        sys.exit(0)
    print(f"Testing {model_path}", flush=True)

    # Evaluate our policy with a separate module, eval_policy
    eval_policy(actor_model=model_path, env =env, n_episodes=args.n_episodes, render=render)


def main(args) -> None:
    """
    Build the env and dispatch to train() or test() by args.mode.
    Parameters:
        args (argparse.Namespace): parsed CLI args
    """
    # build env config with density override if given
    config = {}
    if args.density is not None:
        config["vehicles_density"] = args.density
    if args.collision_reward is not None:
        config["collision_reward"] = args.collision_reward	
        config["normalize_reward"] = False
    # Creates the environment we'll be running
    env = FlattenObservation(gym.make(Config.ENV_NAME,  
                                      render_mode='human' if args.mode == 'test' else 'rgb_array', 
                                      config=config))

	# Train or test, depending on the mode specified    
    if args.mode == 'train':
        train(args, env)
    else:
        test(args, env, args.render)

if __name__ == '__main__':
    args = get_args()     # Parse arguments from command line
    main(args)