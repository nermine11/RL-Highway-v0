"""
    eval_policy.py : evaluate a trained DDQN policy on highway-v0.

    Same style as eval_policy.py (PPO):
        - load a trained network from a .pth file
        - run n_episodes with fixed seeds (paired comparison across models)
        - log per-episode summary (_log_summary)
        - log aggregated mean summary (_log_mean_summary)
"""
from typing import Any

import numpy as np
import torch
import gymnasium as gym

from highway.DDQN.DDQN_model import DDQN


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


def load_model(path: str, obs_dim: int, act_dim: int) -> DDQN:
    """
    Load a trained DDQN model from a .pth file.

    Parameters:
        path (str): path to saved DDQN weights (e.g. 'models/highway_dqn.pth')
        obs_dim (int): number of features in a state (25 for highway-v0 + FlattenObservation)
        act_dim (int): number of discrete actions (5 for highway-v0 DiscreteMetaAction)

    Returns:
        DDQN: the Q-network with trained weights loaded, in eval mode.
    """
    model = DDQN(obs_dim, act_dim)
    model.load_state_dict(torch.load(path))
    model.eval()
    return model


def run_episode(model: DDQN, env: gym.Env, seed:int, render: bool = False) -> dict[str, Any]:
    """
    Run one complete episode of highway-v0 with a trained DDQN and return
    per-episode driving metrics.

    Note: DDQN's evaluation is always deterministic (argmax over Q-values)

    """
    obs, _ = env.reset(seed=seed)                         # Reset the episode to initial state
    done: bool = False

    speeds = []                                   # speeds
    ep_return: float = 0.0                        # episode return
    crashed: bool = False                         # Was a collision detected?
    terminated: bool = False                      # Did episode end because of a failure or crash?
    truncated: bool = False                       # Did episode end because of time limit?

    # Record start x (longitudinal position)
    x_start = float(env.unwrapped.vehicle.position[0])

    while not done:
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)  # obs → (1, 25) tensor
        with torch.no_grad():                                        # no gradient needed for evaluation
            q_values = model(obs_t)                                  # forward pass → (1, 5) Q-values
            action = int(q_values.argmax(dim=-1).item())             # greedy action = highest Q
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if render:
            env.render()
        ep_return += float(reward)                                # accumulate reward
        speeds.append(float(info.get('speed', 0.0)))              # accumulate speed
        crashed = crashed or bool(info.get('crashed', False))     # sticky crash flag

    x_end = float(env.unwrapped.vehicle.position[0])              # End position

    return {
        'length':      len(speeds),
        'action':      action,
        'return':      ep_return,
        'mean_speed':  float(np.mean(speeds)) if speeds else 0.0,
        'progress':    x_end - x_start,
        'completed':   truncated and not terminated,     # reached time limit without crashing
        'crashed':     crashed or terminated,            # terminated implies crash / off-road
        'terminated':  terminated,
        'truncated':   truncated,
    }


def eval_policy(actor_model: str, env: gym.Env,
                    n_episodes: int = 50, render: bool = False,
                    seed: int = 12345) -> None:
    """
    Evaluate a trained DDQN policy on highway-v0 over a fixed number of episodes.
    Logs per-episode summaries and a mean summary.
    """
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    # Load in the DDQN model
    model = load_model(actor_model, obs_dim, act_dim)

    results = []
    for i in range(n_episodes):
        ep = run_episode(model, env,render=render,seed = seed + i)
        results.append(ep)
        _log_summary(ep, i)

    env.close()

    # Aggregate
    mean = {
        'mean_speed':        float(np.mean([e['mean_speed'] for e in results])),
        'progress':          float(np.mean([e['progress']   for e in results])),
        'percent_completed': 100.0 * float(np.mean([e['completed'] for e in results])),
        'collision_rate':    100.0 * float(np.mean([e['crashed']   for e in results])),
        'mean_return':       float(np.mean([e['return']     for e in results])),
        'mean_length':       float(np.mean([e['length']     for e in results])),
        'n_episodes':        n_episodes,
    }
    _log_mean_summary(mean)