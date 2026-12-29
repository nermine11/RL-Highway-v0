"""
	This file contains the arguments to parse at command line.
	File main.py will call get_args, which then the arguments
	will be returned.
"""
import argparse
import Config

def get_args():
    """
    Parse CLI arguments for the DDQN entry point.
    """
    parser = argparse.ArgumentParser(
        description='DDQN on highway-v0 :train or test'
    )

    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'test'],
                        help='run mode: train or test (default: train)')
    parser.add_argument('--seed', type=int, default=None,
                        help='random seed for reproducibility')
    parser.add_argument('--model', type=str, default='',
                        help='path to saved DQN model (.pth); empty → Config.DQN_MODEL_PATH')
    parser.add_argument('--model_path', type=str, default=None,
                        help='path to save our DQN model (.pth);')
    parser.add_argument('--n_episodes', type=int, default=50,
                        help='number of evaluation episodes (test mode)')
    parser.add_argument('--save', action=argparse.BooleanOptionalAction, default=True,
                        help='save model after training (default: True)')
    parser.add_argument('--render', action='store_true', help='Enable visual rendering during test mode')       
    parser.add_argument('--collision_reward', type=float, default=None, help='Override collision_reward in highway-v0')
        # ─── hyperparameter overrides (for the sweep) ───────────
    parser.add_argument('--lr', type=float, default=None,
                        help=f'learning rate override (default: Config.LEARNING_RATE={Config.LEARNING_RATE})')
    parser.add_argument('--gamma', type=float, default=None,
                        help=f'discount factor override (default: Config.GAMMA={Config.GAMMA})')
    parser.add_argument('--eps_decay', type=float, default=None,
                        help=f'epsilon decay per step override (default: Config.EPSILON_DECAY={Config.EPSILON_DECAY})')
    parser.add_argument('--total_episodes', type=int, default=None,
                        help=f'training episodes override (default: Config.TOTAL_EPISODES={Config.TOTAL_EPISODES})')
    parser.add_argument('--log_freq', type=int, default=None,
                        help=f'log frequency override in episodes (default: Config.LOG_FREQ_EPISODES={Config.LOG_FREQ_EPISODES})')
    parser.add_argument('--density', type=float, default=None,
                    help='vehicles_density override (default: None → env default 1.0)')
    return parser.parse_args()