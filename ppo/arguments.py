"""
	This file contains the arguments to parse at command line.
	File main.py will call get_args, which then the arguments
	will be returned.
"""
import argparse

def get_args():
	"""
		Description:
		Parses arguments at command line.

		Parameters:
			None

		Return:
			args : the arguments parsed
	"""
	parser = argparse.ArgumentParser()
	parser.add_argument('--ppo_optim', dest='optimized', action='store_true')         	# A flag for optimization
	parser.add_argument('--seed', dest='seed', type=int, default=None)             # An int for our seed
	parser.add_argument('--mode', dest='mode', type=str, default='train', help='can be train or test')              # can be 'train' or 'test'
	parser.add_argument('--n_episodes', type=int, default=50, help='number of episodes')
	parser.add_argument('--clip', type=float, default=None, help='PPO clip parameter (default: Config.CLIP)')
	parser.add_argument('--actor_model', dest='actor_model', type=str, default='', help='your actor model filename')     # your actor model filename
	parser.add_argument('--critic_model', dest='critic_model', type=str, default='', help='your critic model filename')   # your critic model filename
	parser.add_argument('--save', action=argparse.BooleanOptionalAction, default=True,
						help='save model weights after training (default: True)')
	parser.add_argument('--save_actor_model_path', dest='actor_model_path', type=str, default='',
                    help='path to save actor model weights')
	parser.add_argument('--save_critic_model_path', dest='critic_model_path', type=str, default='',
						help='path to save critic model weights')
	parser.add_argument('--density', type=float, default=None,
						help='vehicles_density override (default: None → env default 1.0)')
	parser.add_argument('--collision_reward', type=float, default=None, help='Override collision_reward in highway-v0')
	args = parser.parse_args()

	return args
