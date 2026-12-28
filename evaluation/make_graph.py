"""
    make_graph.py: plot PPO vs DQN learning curves
"""
import matplotlib.pyplot as plt

from extract import get_file_locations, extract_data


def graph_data(paths) -> None:
    for data in extract_data(paths):
        env   = data['env']
        seeds = data['seeds']
        ppo   = data['ppo']
        dqn   = data['dqn']

        plt.figure(figsize=(10, 6))

        # PPO : green
        if ppo['x_mean']:
            plt.plot(ppo['x_mean'], ppo['y_mean'], 'go-', alpha=0.8, label='PPO')
            plt.fill_between(ppo['x_mean'], ppo['y_low'], ppo['y_high'],
                             color='g', alpha=0.3)

        # DQN :red 
        if dqn['x_mean']:
            plt.plot(dqn['x_mean'], dqn['y_mean'], 'rs-', alpha=0.8, label='DQN')
            plt.fill_between(dqn['x_mean'], dqn['y_low'], dqn['y_high'],
                             color='r', alpha=0.3)

        plt.title(f'{env}: PPO vs DQN on seeds {seeds}')
        plt.xlabel('Total Timesteps So Far')
        plt.ylabel('Average Episodic Return')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()


def main() -> None:
    paths = get_file_locations()
    graph_data(paths)


if __name__ == '__main__':
    main()