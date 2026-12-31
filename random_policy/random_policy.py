"""
    random_policy.py: run uniform random policy for 100k steps across seeds
    and write logs in the exact same format as PPO/DDQN for extract.py / make_graph.py
"""
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple

import gymnasium as gym
import highway_env
import numpy as np
from gymnasium.wrappers import FlattenObservation

OUT_DIR = Path("random_policy")


def _run_seed(args: Tuple[str, int, int, int]) -> Path:
    env_name, seed, total_timesteps, n_points = args
    gym.register_envs(highway_env)
    x_points = np.linspace(total_timesteps // n_points, total_timesteps, n_points, dtype=int)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / f"{env_name}-random-{seed}.txt"

    env = FlattenObservation(gym.make(env_name, render_mode=None))
    obs, _ = env.reset(seed=seed)

    steps = 0
    ep_return = 0.0
    ep_len = 0
    window_returns = []
    window_lens = []

    with open(log_path, "w", encoding="utf-8") as f:
        for iteration, target_step in enumerate(x_points, start=1):
            t_start = time.time()

            while steps < target_step:
                action = env.action_space.sample()
                obs, reward, terminated, truncated, _ = env.step(action)
                ep_return += float(reward)
                ep_len += 1
                steps += 1
                if terminated or truncated:
                    window_returns.append(ep_return)
                    window_lens.append(ep_len)
                    ep_return = 0.0
                    ep_len = 0
                    obs, _ = env.reset()

            iter_secs = time.time() - t_start
            avg_len = float(np.mean(window_lens)) if window_lens else 0.0
            avg_ret = float(np.mean(window_returns)) if window_returns else 0.0
            window_returns = []
            window_lens = []

            block = (
                f"\n-------------------- Iteration #{iteration} --------------------\n"
                f"Average Episodic Length: {round(avg_len, 2)}\n"
                f"Average Episodic Return: {round(avg_ret, 2)}\n"
                f"Average Loss: 0.0\n"
                f"Timesteps So Far: {steps}\n"
                f"Iteration took: {round(iter_secs, 2)} secs\n"
                f"------------------------------------------------------\n"
            )
            f.write(block)
            f.flush()
            print(f"[Seed {seed}] Iter #{iteration:>2}/{n_points} | steps={steps:>6} | ret={avg_ret:.2f}", flush=True)

    env.close()
    print(f"Seed {seed}: DONE -> {log_path}", flush=True)
    return log_path


if __name__ == "__main__":
    env_name = "highway-v0"
    seeds = [42, 957, 110]
    total_timesteps = 100_000
    n_points = 50

    tasks = [(env_name, s, total_timesteps, n_points) for s in seeds]
    with ProcessPoolExecutor(max_workers=len(seeds)) as ex:
        paths = list(ex.map(_run_seed, tasks))

    print("Saved logs:", [str(p) for p in paths], flush=True)