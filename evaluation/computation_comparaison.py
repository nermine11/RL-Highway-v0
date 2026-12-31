import matplotlib.pyplot as plt
import numpy as np

# Colors matching your previous plots
PPO_COLOR = '#1f77b4'   # Blue
DDQN_COLOR = '#ff7f0e'  # Orange

fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

# 1. Total Training Duration (in hours)
algos = ['PPO', 'DDQN']
durations_hours = [11216.89 / 3600, 11841.09 / 3600]
duration_labels = ['3h 07m\n(11,217 s)', '3h 17m\n(11,841 s)']

bars1 = axes[0].bar(algos, durations_hours, width=0.5, color=[PPO_COLOR, DDQN_COLOR], edgecolor='white')
axes[0].bar_label(bars1, labels=duration_labels, padding=4, fontsize=9)
axes[0].set_title('Total Training Duration (Seed 42)')
axes[0].set_ylabel('Time (hours)')
axes[0].set_ylim(0, 4.1)
axes[0].grid(axis='y', alpha=0.3)

# 2. Time per 1,000 Timesteps
time_per_1k = [111.11, 114.04]

bars2 = axes[1].bar(algos, time_per_1k, width=0.5, color=[PPO_COLOR, DDQN_COLOR], edgecolor='white')
axes[1].bar_label(bars2, labels=[f'{v:.2f} s' for v in time_per_1k], padding=4, fontsize=9)
axes[1].set_title('Time per 1,000 Timesteps')
axes[1].set_ylabel('Seconds')
axes[1].set_ylim(0, 140)
axes[1].grid(axis='y', alpha=0.3)

# 3. Environment Steps to Reach Target Return
targets = ['Return ≥ 20', 'Return ≥ 25', 'Return ≥ 28']
ppo_steps = [10103, 16131, 32317]
ddqn_steps = [9003, 12129, 15842]

x = np.arange(len(targets))
width = 0.35

bars_ppo = axes[2].bar(x - width / 2, ppo_steps, width, label='PPO', color=PPO_COLOR, edgecolor='white')
bars_ddqn = axes[2].bar(x + width / 2, ddqn_steps, width, label='DDQN', color=DDQN_COLOR, edgecolor='white')

axes[2].bar_label(bars_ppo, labels=[f'{v:,}' for v in ppo_steps], padding=3, fontsize=8)
axes[2].bar_label(bars_ddqn, labels=[f'{v:,}' for v in ddqn_steps], padding=3, fontsize=8)
axes[2].set_title('Steps to Reach Target Performance')
axes[2].set_ylabel('Environment Steps')
axes[2].set_xticks(x)
axes[2].set_xticklabels(targets)
axes[2].set_ylim(0, 39000)
axes[2].legend()
axes[2].grid(axis='y', alpha=0.3)

fig.suptitle('PPO vs DDQN Computational & Sample Efficiency Comparison (highway-v0, Seed 42)', fontsize=13)
plt.tight_layout()
plt.savefig('ppo_vs_ddqn_efficiency.png', dpi=300, bbox_inches='tight')
plt.show()