"""
	This file is the executable for running PPO. It is based on this medium article: 
	https://medium.com/@eyyu/coding-ppo-from-scratch-with-pytorch-part-1-4-613dfc1b14c8
"""

import gymnasium as gym
import sys
import torch
from gymnasium.wrappers import FlattenObservation

from arguments import get_args
from ppo import PPO
from network import FeedForwardNN
from eval_policy import eval_policy

import Config

def train(args, env, hyperparameters, actor_model, critic_model):
	"""
		Trains the model.

		Parameters:
			env - the environment to train on
			hyperparameters - a dict of hyperparameters to use, defined in main
			actor_model - the actor model to load in if we want to continue training
			critic_model - the critic model to load in if we want to continue training

		Return:
			None
	"""	
	print(f"Training", flush=True)
	# Import ppo
	if args.optimized:
		from ppo_optimized import PPO
	else:
		from ppo import PPO

	# Create a model for PPO.
	model = PPO(env=env, **hyperparameters)

	# Tries to load in an existing actor/critic model to continue training on
	if actor_model != '' and critic_model != '':
		print(f"Loading in {actor_model} and {critic_model}...", flush=True)
		model.actor.load_state_dict(torch.load(actor_model))
		model.critic.load_state_dict(torch.load(critic_model))
		print(f"Successfully loaded.", flush=True)
	elif actor_model != '' or critic_model != '': # Don't train from scratch if user accidentally forgets actor/critic model
		print(f"Error: Either specify both actor/critic models or none at all. We don't want to accidentally override anything!")
		sys.exit(0)
	else:
		print(f"Training from scratch.", flush=True)

	# Train the PPO model with a specified total timesteps
	model.learn(
		total_timesteps=Config.TOTAL_TIMESTEPS,
		save=args.save,
		actor_model_path=args.actor_model_path,
		critic_model_path=args.critic_model_path,
	)
	
def test(env:gym.Env, actor_model:str, n_episodes:int)-> None:
	"""
		Tests the model.

		Parameters:
			env ; the environment to train on
			actor_model: the actor model to load in
			n_episodes: the number of episodes to run

		Return:
			None
	"""
	print(f"Testing {actor_model}", flush=True)

	# If the actor model is not specified, then exit
	if actor_model == '':
		print(f"Didn't specify model file. Exiting.", flush=True)
		sys.exit(0)

	# Evaluate our policy with a separate module, eval_policy, to demonstrate
	# that once we are done training the model/policy with ppo.py, we no longer need
	# ppo.py since it only contains the training algorithm. The model/policy itself exists
	# independently as a binary file that can be loaded in with torch.
	eval_policy(actor_model=actor_model, env =env, deterministic=True, n_episodes=n_episodes, render=True)
	

def main(args):
	"""
		The main function to run.

		Parameters:
			args - the arguments parsed from command line

		Return:
			None
	"""
	# Here's where you can set hyperparameters for PPO
	hyperparameters = {
		'timesteps_per_batch':       Config.TIMESTEPS_PER_BATCH,
		'max_timesteps_per_episode': Config.MAX_TIMESTEPS_PER_EPISODE,
		'gamma':                     Config.GAMMA,
		'n_updates_per_iteration':   Config.N_UPDATES_PER_ITERATION,
		'lr':                        Config.LR,
		'clip':						 args.clip if args.clip is not None else Config.CLIP,		
		'save_freq':                 Config.SAVE_FREQ,
		'seed':                      args.seed,
		'render':                    Config.RENDER,
		'render_every_i':            Config.RENDER_EVERY_I,
		'max_grad_norm':             Config.MAX_GRAD_NORM,
		'ent_coef':                  Config.ENT_COEF,
		'num_minibatches':           Config.NUM_MINIBATCHES,
	}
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
		train(args, env=env, hyperparameters=hyperparameters, actor_model=args.actor_model, critic_model=args.critic_model)
	else:
		test(env=env, actor_model=args.actor_model, n_episodes=args.n_episodes)

if __name__ == '__main__':
	args = get_args() # Parse arguments from command line
	main(args)
