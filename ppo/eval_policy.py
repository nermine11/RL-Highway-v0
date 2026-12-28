"""
    Evaluate a trained PPO actor on highway-v0.
    Computes: mean speed, travel progress, % completed without premature termination.
    Used by main.py test mode, not to be run alone
    """
from typing import Any

import numpy as np
import torch
import gymnasium as gym
import highway_env
from torch.distributions import Categorical
import time
from network import FeedForwardNN

def _log_summary(ep: dict, ep_num: int) -> None:
    """
    Print the summary for one episode.
    """
    print(flush=True)
    print(f"-------------------- Episode #{ep_num} --------------------", flush=True)
    print(f"Action:           {ep['action']}", flush=True)
    print(f"Episodic Length:  {ep['length']}", flush=True)
    print(f"Episodic Return:  {ep['return']:.2f}", flush=True)
    print(f"Mean Speed:       {ep['mean_speed']:.2f} m/s", flush=True)
    print(f"Progress:         {ep['progress']:.1f} m", flush=True)
    print(f"Completed:        {ep['completed']}", flush=True)
    print(f"Crashed:          {ep['crashed']}", flush=True)
    print("------------------------------------------------------", flush=True)
    print(flush=True)


def _log_mean_summary(means: dict) -> None:
    """
    Print the aggregated mean summary across all evaluated episodes.
    """
    print(flush=True)
    print("==================== MEAN SUMMARY ====================", flush=True)
    print(f"Mean Speed:       {means['mean_speed']:.2f} m/s", flush=True)
    print(f"Mean Progress:    {means['progress']:.1f} m", flush=True)
    print(f"Percent Completed:{means['percent_completed']:.2f} %", flush=True)
    print(f"Collision Rate:   {means['collision_rate']:.2f} %", flush=True)
    print(f"Mean Return:      {means['mean_return']:.2f}", flush=True)
    print(f"Mean Length:      {means['mean_length']:.2f}", flush=True)
    print(f"n_episodes:       {means['n_episodes']}", flush=True)
    print("======================================================", flush=True)
    print(flush=True)


def load_actor(path:str, obs_dim:int, act_dim:int) -> FeedForwardNN:
    """
    Takes the path to a saved .pth file and the sizes of
    the network's input and output. Returns a ready-to-use actor
    Parameters:
        path (str): path to the saved actor weights file (e.g. 'models/seed42_actor.pth')
        obs_dim (int): number of features in a state ( 25 for highway-v0 + FlattenObservation)
        act_dim (int): number of discrete actions ( 5 for highway-v0 DiscreteMetaAction)
    
    Returns:
        FeedForwardNN: the actor network with the trained weights loaded,
        switched to evaluation mode, ready for inference.
    
    """
    # Build our policy the same way we build our actor model in PPO
    actor = FeedForwardNN(obs_dim, act_dim)							# Create the actor networ
    # Load in the actor model saved by the PPO algorithm
    actor.load_state_dict(torch.load(path))		                    # Get the weights and biases from the file
    actor.eval()													# To tell we are not training, we are evaluating
    return actor


def run_episode(actor: FeedForwardNN, env: gym.Env, deterministic:bool, render:bool=False)-> dict[str, Any]:
    """
    Run one complete episode of highway-v0 with a trained actor and return
    per-episode driving metrics.
    
    """
    obs, _ = env.reset()						# Reset the episode to intial state
    done:bool = False

    speeds = []									# speeds
    ep_return:float = 0.0						# episode return
    crashed:bool = False						# Was a collision detected?
    terminated:bool = False						# Did episode end because of a failure or crash?
    truncated:bool = False						# Did episode end because of time limit?

    # Record start x (longitudinal position)
    x_start = float(env.unwrapped.vehicle.position[0])

    while not done:
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)  # Convert the current observation from numpy to a PyTorch tensor, in the shape the network expects
        with torch.no_grad():										 # Turn off gradient computation since it costs mempry and time and is not needed
            logits = actor(obs_t)									 # Run the actor network
			# Choose and action: the max or randomly 
            if deterministic:
                action = int(logits.argmax(dim=-1).item())		
            else:
                action = int(Categorical(logits=logits).sample().item())
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if render:
            env.render()
            #time.sleep(0.05)     # 20 FPS — visible per-step playback
        ep_return += float(reward)								# Save the reward from this episode
        speeds.append(float(info.get('speed', 0.0)))			# Save the speed
        crashed = crashed or bool(info.get('crashed', False))	# if we crashed, keep it true for rest of the episode

    x_end = float(env.unwrapped.vehicle.position[0])			# End position

    return {
        'length': len(speeds),
        'action'    : action,
        'return': ep_return,
        'mean_speed': float(np.mean(speeds)) if speeds else 0.0,
        'progress': x_end - x_start,
        'completed': truncated and not terminated,     # reached time limit without crashing
        'crashed': crashed or terminated,              # terminated implies crash/off-road
        'terminated': terminated,
        'truncated': truncated,
    }


def eval_policy(actor_model:str,env:gym.Env, deterministic:bool, n_episodes:int=50, render:bool=False, seed:int=12345)-> None:
    """
    Evaluate a trained actor on highway-v0 over a fixed number of episodes
    and return aggregated driving-efficiency metrics.
    """

    #env = FlattenObservation(gym.make('highway-v0', render_mode="human"))
   	# Extract out dimensions of observation and action spaces
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    # Load in the actor model saved by the PPO algorithm
    actor = load_actor(actor_model, obs_dim, act_dim)	 # rebuild network + load trained weights

    results = []
    # Run for n_episodes
    for i in range(n_episodes):
        env.reset(seed=seed + i)        # used to initialize the environment’s PRNG (np_random) and the read-only attribute np_random_seed:
										#  decides the random starting scene of the episode: where the other cars spawn, how fast they start, and which lane they're in
        ep = run_episode(actor, env, deterministic=deterministic, render=render)
        results.append(ep)
        _log_summary(ep, i)

    env.close()

    # Aggregate
    mean = {
        'mean_speed':       	float(np.mean([e['mean_speed'] for e in results])),
        'progress':         	float(np.mean([e['progress'] for e in results])),  # The mean distance traveled
        'percent_completed':   100.0 * float(np.mean([e['completed'] for e in results])), # How many lanes were completed
        'collision_rate':  	 	100.0 * float(np.mean([e['crashed'] for e in results])),
        'mean_return':     		float(np.mean([e['return'] for e in results])),
        'mean_length':      	float(np.mean([e['length'] for e in results])),  # Mean number of steps of the episode
        'n_episodes':       	n_episodes,
    }
    _log_mean_summary(mean)


