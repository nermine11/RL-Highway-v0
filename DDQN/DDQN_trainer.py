import Config 
from Replay_buffer import ReplayBuffer
from highway.DDQN.DDQN_model import DDQN
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import numpy as np
import time

class DDQNTrainer:
    def __init__(self, env, main_network: DDQN, target_network:DDQN, optimizer, replay_buffer:ReplayBuffer, gamma, batch_size, target_update_frequency,epsilon,       
        eps_decay ,
        log_freq,
        model_path) -> None:
        """
        Initializes the components used for training
        Parameters:
            env: the environment in which the agent operates
            main_network: the main neural network that is being trained
            target_network: the target neural network used for stabilizing Q value estimates
            optimizer: used for updating the weights of the main network
            replay_buffer: buffer for storing and sampling experiences
            gamma: discount factor for future rewards
            batch_size: number of experiences sampled from the replay_buffer for each training step
            target_update_frequency: the frequency at which the target network weights are updated to match the main network weights # TODO in seconds?
            step_count: A counter to keep track of the steps taken during training
        """
        self.env = env
        self.main_network = main_network
        self.target_network = target_network
        self.optimizer = optimizer
        self.replay_buffer = replay_buffer
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_frequency = target_update_frequency
        self.step_count = 0
        self.epsilon   = epsilon
        self.eps_decay = eps_decay
        self.log_freq = log_freq
        self.model_path = model_path
        # logger 
        self.logger = {
            't_so_far':      0,          # total env steps taken so far
            'i_so_far':      0,          # iteration counter (every LOG_FREQ episodes)
            'batch_lengths': [],         # episode lengths in this log window
            'batch_returns': [],         # episode returns in this log window
            'batch_losses':  [],         # losses from update_network in this log window
            'delta_t':       time.time_ns(),
        }
        

        
    def E_greedy(self, state: np.ndarray) -> int:
        """
        Choose an action using epsilon-greedy exploration.
        Parameters:
            state (np.ndarray): the current observation
        Returns:
            int: the chosen action index in {0, …, action_dim - 1}
        """
        possible_actions = self.main_network(torch.FloatTensor(state).unsqueeze(0))
        if np.random.uniform(0, 1) <= self.epsilon:
            return int(self.env.action_space.sample())           # Explore:pick a uniformly random action from the action space
        else:
            return int(possible_actions.argmax(dim=1).item())     # Exploit : pick the highest-Q action


    def train(self, num_episodes:int, save, save_video=Config.SAVE_VIDEO) -> float:
        """
        Training loop to train our DDQN
        Inside the training loop, the agent interacts with the environment, collects experiences, updates the network and tracks performance
        Parameters:
            num_episodes(int): number of episodes
            save(bool): if we want to save the trained model in a file or not
        Returns:
            float: average reward over all episodes
        """
        # Create a VideoWriter to save the rendering
        #if save_video:
        #    self.video = VideoRecorder(self.env, f'{os.path.dirname(__file__)}/training.mp4', enabled=True)
        total_rewards = []
        t_so_far = 0 						# Timesteps simulated so far
        i_so_far = 0                        # counter of log iterations ( how  many times we logged) 
        for episode in range(num_episodes):
            # reset the environment
            # TODO: refractor in a method
            state, _ = self.env.reset() # Initializes the env and returns the initial state
            done = False                # Indicates the episode is not finished
            total_reward = 0            # initalizes the total reward for the current episode
            episode_length = 0          # Number of steps in the current episode
            # Training loop
            while not done:
                t_so_far += 1				  # Calculate how many timesteps we collected
                episode_length += 1
                #self.env.render()
                #if save_video:
                #    self.video.capture_frame()
                #action = self.main_network(torch.FloatTensor(state).unsqueeze(0)).argmax(dim=1).item() # selects the action with highest Q value
                action = self.E_greedy(state) # selects the action using epsilon greedy 
                next_state, reward, terminated, truncated, _ = self.env.step(action) # env.step runs one timestamps of the environments dynmaics ->(observation, reward, terminated, truncated, info).
                done = terminated or truncated  
                self.replay_buffer.push(state, action, reward, next_state, terminated)  # We use terminated instead of done because only crash ends the episode (no future); time-limit cut (truncated) still has future 
                state = next_state
                total_reward += reward
                self.epsilon = max(Config.MIN_EPSILON, self.epsilon * self.eps_decay)   #decay per time step
                # Update the network if the replay buffer has enough experiences
                if len(self.replay_buffer) >= self.batch_size:
                    loss = self.update_network()
                    self.logger['batch_losses'].append(loss)    # collect loss for the log window

            # The episode is done
            # Logging
            total_rewards.append(total_reward)
            #print(f"Episode {episode}, Total Reward: {total_reward}")
            self.logger['batch_returns'].append(total_reward)
            self.logger['batch_lengths'].append(episode_length)        # contains the lengths of each episode

            # iteration log
            if (episode + 1) % self.log_freq == 0:
                i_so_far += 1                        # local counter 
                # Logging timesteps so far and iterations so far 
                self.logger['t_so_far'] = t_so_far
                self.logger['i_so_far'] = i_so_far
                self._log_summary()
                
        # Save the model after training
        if(save):
            torch.save(self.main_network.state_dict(), self.model_path)
            print("Saved model to disk")
        #if save_video:
        #    self.video.close()
        # Close the env and return average reward over all episodes
        #self.env.close() # closes the env
        return sum(total_rewards) / len(total_rewards)


    def update_network(self) ->float:
        """
        Update the main network and periodically the target network
        """
        # Get the experience samples
        state_batch, action_batch, reward_batch, next_state_batch, done_batch = self.replay_buffer.sample(self.batch_size)   

        # Convert to tensors
        state_batch = torch.FloatTensor(state_batch)
        action_batch = torch.LongTensor(action_batch)
        reward_batch = torch.FloatTensor(reward_batch)
        next_state_batch = torch.FloatTensor(next_state_batch)
        done_batch = torch.FloatTensor(done_batch)

        # Calculate the current Q-values for each action taken
        q_values = self.main_network(state_batch).gather(1, action_batch.unsqueeze(1)).squeeze(1)

        # Calculate the target Q-values
        with torch.no_grad():
            # 1. Main network selects the best action for next_state
            best_actions = self.main_network(next_state_batch).argmax(dim=1, keepdim=True)
            # 2. Target network evaluates that chosen action
            next_q_values = self.target_network(next_state_batch).gather(1, best_actions).squeeze(1) 
        # Best single Q value for each state
        expected_q_values = reward_batch + self.gamma * next_q_values * (1 - done_batch) # Uses the bellman equation of reward*gamma + future rewards
                                                                                         # 1 - done_batch is 0 if the episode has ended, so next Q values should be 0,

        # Compute the loss ( same as the one in the course )
        loss = nn.MSELoss()(q_values, expected_q_values)                
        loss_value = loss.item()                    

        # Optimize the model
        self.optimizer.zero_grad()        # Sets gradient of each model parameter(weights) to zero.
        loss.backward()                   # Computes the gradient of the loss of each weight and stores it in the gradient .grad
                                          # After zero_grad(), all .grad = 0. After backward(), each .grad holds its real gradient.
        self.optimizer.step()             # uses the suggestions of loss.backwards() to make actual decisions about where to actually step

        # Periodically update the target network
        if self.step_count % self.target_update_frequency == 0:
            self.target_network.load_state_dict(self.main_network.state_dict())
                                                                        
        self.step_count += 1
        return loss_value


    def _log_summary(self) -> None:
        """
        Print an iteration summary — same format as PPO._log_summary.
        """
        delta_t = self.logger['delta_t']
        self.logger['delta_t'] = time.time_ns()
        delta_t = (self.logger['delta_t'] - delta_t) / 1e9
        delta_t = str(round(delta_t, 2))

        t_so_far = self.logger['t_so_far']       
        i_so_far = self.logger['i_so_far']        

        avg_ep_lens = np.mean(self.logger['batch_lengths'])
        avg_ep_rews = np.mean(self.logger['batch_returns'])
        avg_loss    = np.mean(self.logger['batch_losses']) if self.logger['batch_losses'] else 0.0

        print(flush=True)
        print(f"-------------------- Iteration #{i_so_far} --------------------", flush=True)
        print(f"Average Episodic Length: {round(avg_ep_lens, 2)}", flush=True)
        print(f"Average Episodic Return: {round(avg_ep_rews, 2)}", flush=True)
        print(f"Average Loss: {round(avg_loss, 5)}", flush=True)
        print(f"Timesteps So Far: {t_so_far}", flush=True)
        print(f"Iteration took: {delta_t} secs", flush=True)
        print(f"------------------------------------------------------", flush=True)
        print(flush=True)

        # reset window accumulators only
        self.logger['batch_lengths'] = []
        self.logger['batch_returns'] = []
        self.logger['batch_losses']  = []