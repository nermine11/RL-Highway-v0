from network import FeedForwardNN
from torch.distributions import MultivariateNormal
from torch.distributions import Categorical
from typing import List, Tuple
import numpy as np
import torch
from torch.optim import Adam
from torch import nn
import time

"""
For DQN:
- Weights in neural network are used to take state s and return V or a set of Q values
-  The goal is to adjust the parameters w to minimize the difference between the predicted value and the target value
to minimize the squared error between the target and the prediction (td error)
we update the weights using stochastic gradient descnet to move the prediction closer tho the target

- Critic updates action value function parameters w
- Actor updates policy parameters O in direction suggested by critic, essentially the parametrized policy 𝜋𝜃(a|s) that we want to 
optimize, its goal is to learn the parameters O that maximized expected return.
It takes the current state s as input and outputs a probability distribution over actions or the parameters of a distribution

AT step 6, that is the loss function, and we compute its gradient with respect to eacch weight

- see why retain_graph = true




"""

class PPO:
	def __init__(self, env, **hyperparameters) -> None:
		"""
        Defines the PPO class, and initalizes actor and critic networks
        Parameters:
            env  : the environment that we run PPO on
        """
		# Extract environment information
		self.env = env
		self.obs_dim = env.observation_space.shape[0]		# Number of features in the state  ( nb of vehicles * nb_features per car)
		self.act_dim = env.action_space.n					# Number of actions 5
		self._init_hyperparameters(hyperparameters)			# Initialize the hyperparameters

		# ALG step 1
		# Initialize actor and critic networks ( initializes the policy parameters)
		self.actor = FeedForwardNN(self.obs_dim, self.act_dim ) # takes the features of a state and outputs the probability of each action
		self.critic = FeedForwardNN(self.obs_dim, 1 ) # takes the features of a state and outputs its value ( since its 1 we output 1 value)
		self.actor_optim = Adam(self.actor.parameters(), lr=self.lr)	# Actor optimizer
		self.critic_optim = Adam(self.critic.parameters(), lr=self.lr)  # Critic optimizer
		# This logger will help us with printing out summaries of each iteration
		self.logger = {
			'delta_t': time.time_ns(),
			't_so_far': 0,          # timesteps so far
			'i_so_far': 0,          # iterations so far
			'batch_lens': [],       # episodic lengths in batch
			'batch_rews': [],       # episodic returns in batch
			'actor_losses': [],     # losses of actor network in current iteration
		}

	def _init_hyperparameters(self, hyperparameters) -> None:
		"""
		Initializes the hyperparameters
        Parameters:
            self
		"""
		# Default values for hyperparameters, will need to change later
		self.timestamps_per_batch 		:int   = 4800      		# Timestamps per batch
		self.max_timestamps_per_episode :int   = 1600  			# timestamps per episode so 3 episodes per batch
		self.gamma                      :float = 0.95           # discount factor
		self.n_updates_per_iteration    :int   = 5              # number of epochs (chosen randomly)
		self.clip                       :float = 0.2            # As recommended by the paper
		self.lr                         :float = 0.005          # learning rate (chosen randomly)
		self.num_minibatches			:int   = 10				# Number of minibatches
		self.ent_coef                   :float = 0.01           # Entropy coefficient
		self.max_grad_norm				:float = 0.5			# the cap for gradient clipping
		
		# Miscellaneous parameters
		self.render						:bool  = False           # If we should render during rollout
		self.render_every_i 			:int   = 10             # Only render every n iterations
		self.seed                              = None  			# Sets the seed of our program, used for reproducibility of results
		self.save_freq                  :int   = 1             # How often we save in number of iterations

		# Change any default values to custom values for specified hyperparameters
		for param, val in hyperparameters.items():
			exec('self.' + param + ' = ' + str(val))

		'''
		Sets the seed if specified affects:
		- Initial network weights & biases
		- Action sampling
		'''
		if self.seed != None:
			# Check if our seed is valid first
			assert(type(self.seed) == int)

			# Set the seed 
			torch.manual_seed(self.seed)
			print(f"Successfully set seed to {self.seed}")

	def learn(self, total_timesteps:int):
		print(f"[learn] starting, total={total_timesteps}", flush=True)
		t_so_far  = 0  						# Timesteps simulated so far
		i_so_far = 0 						# Iterations ran so far
		while t_so_far < total_timesteps:	# ALG STEP 2
			#ALG STEP 3
			batch_obs, batch_actions, batch_log_probs, batch_rewards_to_go, batch_lengths = self.rollout()
			t_so_far += np.sum(batch_lengths)				  # Calculate how many timesteps we collected this batch   
			i_so_far += 1									  # Increment the number of iterations
	
			# Logging timesteps so far and iterations so far
			self.logger['t_so_far'] = t_so_far
			self.logger['i_so_far'] = i_so_far		
			
			#Calculate V_{phi, k} we ignore the log probs here
			V,_,_= self.evaluate(batch_obs, batch_actions)
			# ALG step 5
			A_k: torch.Tensor = batch_rewards_to_go - V.detach()    # Q -V ( you get a table for each step) (timesteps per batch) or G(T) of MC - V (see more later)
			A_k = (A_k - A_k.mean()) / (A_k.std() + 1e-10)			# Normalize advantages
			
			# Optim2: mini batches
			nb_timesteps = batch_obs.size(0)    # Get the nb of timesteps per batch (here 4800)
			indexes = np.arange(nb_timesteps)   # create a table with values from 0 to nb_timesteps
			minibatch_size = nb_timesteps // self.num_minibatches # size of the minibatches is number of timesteps/number of minibatches 
		
			# Use the rollout batch I collected n times to update the policy
			for _ in range(self.n_updates_per_iteration):
				# decay the learning rate from self.lr to almost 0 at total_timesteps
				# to stabilize the optimization process, leading to more effective training of PPO
				frac = (t_so_far - 1.0) / total_timesteps
				new_lr = self.lr * (1.0 - frac)
				new_lr = max(new_lr, 0.0)
				self.actor_optim.param_groups[0]["lr"] = new_lr
				self.critic_optim.param_groups[0]["lr"] = new_lr

				# divide the whole batch into mini batches randomly
				np.random.shuffle(indexes) 			
				for start in range(0, nb_timesteps, minibatch_size):
					end = start + minibatch_size
					idx = indexes[start:end]
					mini_obs = batch_obs[idx]
					mini_actionss = batch_actions[idx]
					mini_log_prob = batch_log_probs[idx]
					mini_advantage = A_k[idx]
					mini_rewards_to_go = batch_rewards_to_go[idx]

					# epoch code
					V, curr_log_probs, entropy = self.evaluate(mini_obs, mini_actionss)    						# calculate pi_theta(a_t | s_t)
					ratios: torch.Tensor[float] = torch.exp(curr_log_probs - mini_log_prob)           # Calculate the ratio ( number of timestamps per batch, )
					surr1: torch.Tensor[float]  = ratios * mini_advantage										   	# ( number of timestamps per batch, )
					surr2 : torch.Tensor[float] = torch.clamp(ratios, 1- self.clip, 1+ self.clip) * mini_advantage # We bind the ratio between clip-1 and clip+1 ( number of timestamps per batch, )
					actor_loss  = (-torch.min(surr1, surr2)).mean()	    #  we take the mean to generate a single loss : thz loss function ion herehttps://stackoverflow.com/questions/46422845/what-is-the-way-to-understand-proximal-policy-optimization-algorithm-in-rl
					
					# Optim3: entropy to encourage exploration
					entropy_loss = entropy.mean()
					actor_loss = actor_loss - self.ent_coef * entropy_loss
					critic_loss = nn.MSELoss()(V, mini_rewards_to_go)

					# Calculate gradients and perform backward propagation for actor network
					self.actor_optim.zero_grad()			# Sets gradient of each model parameter(weights) to zero.
					actor_loss.backward()	# Computes the gradient of the loss of each weight and stores it in the gradient .grad
															# After zero_grad(), all .grad = 0. After backward(), each .grad holds its real gradient.
					nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm) # calculates the L2 norm of the gradients and scales them down if the norm surpasses the given threshold.			
					self.actor_optim.step()					# uses the suggestions of loss.backwards() to make actual decisions about where to actually step

					# Calculate gradients and perform backward propagation for critic network    
					self.critic_optim.zero_grad()    
					critic_loss.backward()    
					nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm) 
					self.critic_optim.step()
					self.logger['actor_losses'].append(actor_loss.detach())

			# Print a summary of our training so far
			self._log_summary()

			
			# Save our model if it's time, we save the weights up to the i_so_far iteration
			# the files get overwritten so our last file has most of the weights
			# remove the i so far thing later
			
			print("saving the model!")
			torch.save(self.actor.state_dict(), f'models/ppo_optimized/ppo_actor.pth')
			torch.save(self.critic.state_dict(), f'models/ppo_optimized/ppo_critic.pth')
			
			


	def rollout(self) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor, List[int]]:
		"""
		Collect our data during a batch rollout
        Parameters:
            self
		Returns:
			batch_obs	   		(tensor)					# batch observations ( contains the states we go through)
			batch_actions  		(tensor)					# batch actions
			batch_log_probs 	(tensor) 					# log probs of each action
			batch_rewards_to_go (tensor) 					# batch rewards to go
			batch_lengths     	List[int]					# episodic lengths in batch
		"""
		# Batch data
		batch_obs 				:List[np.ndarray] 				= []   		# batch observations ( contains the states we go through)List[ObsType] usually np.ndarray check more 
																			# [[dimension of state_1], [dimension of state 2], ..] (number of timestamps per batch, dimension of the state )  (size all list, size inner list) 
		batch_actions 			:List[np.ndarray]				= []   		# batch actions    										
																			# [[action_timestamp_1], [action_timestamp_2], ...] (number of timestamps per batch, dimenstion of the action ) 

		batch_log_probs 		:List[torch.Tensor[float]] 		= [] 		# log probs of each action
																			# [[log_action_timestamp_1], [log_action_timestamp_2], ...] (number of timestamps per batch, 1) 

		batch_rewards    		:List[List[float]] 				= []    	# batch rewards : immedatiate raw rewards
																			# [[rewards ep_0], [rewards ep_1: 0, 1, 2 ... ], ...] (number of episodes, number of timesteps per episode)
		batch_rewards_to_go     								= []    	# batch rewards to go: total accumulated future rewards with discount
																			# (number of timestamps per batch)
		batch_lengths      		:List[int]						= []		# episodic lengths in batch 
																			# (number of episodes)
		t :int = 0
		while(t < self.timestamps_per_batch):
			obs,_					= self.env.reset() 		# Initializes the env and returns the initial state
			done	   :bool 		= False 				# Indicates the episode is not finished
			ep_rewards :List[float]	= []					# Rewards per episode
			# run for one episode
			# We have (max_timestamps_per_episode) timestamps in one episode
			# We can have less per episode if interrupted by done
			for ep_t in range(self.max_timestamps_per_episode):
				# If render is specified, render the environment, only run on the first episode in the current rollout
				if self.render and (self.logger['i_so_far'] % self.render_every_i == 0) and len(batch_lengths) == 0:
					self.env.render()
				t += 1											 	# Increment timestamps run this batch so far
				batch_obs.append(obs)								# Save the state
				action, log_prob = self.get_action(obs) 			# Get action and log_prob of the action
				next_obs, reward, terminated, truncated, _ = self.env.step(action) # env.step runs one timestamps of the environments dynmaics 
																					   # ->(observation, reward, terminated, truncated, info).
				obs  = next_obs
				done = terminated or truncated	
				# Save reward, action and log prob
				ep_rewards.append(reward)
				batch_actions.append(action)
				batch_log_probs.append(log_prob)
				if done:
					break
			# Collect episodic length and rewards
			batch_lengths.append(ep_t + 1) # Plus 1 because timestep starts at 0
			batch_rewards.append(ep_rewards)
		# Reshape data as tensors
		batch_obs		 = torch.tensor(np.array(batch_obs), dtype=torch.float)
		batch_actions 	 = torch.tensor(batch_actions, dtype=torch.float)
		batch_log_probs	 =  torch.stack(batch_log_probs)  
		# ALG STEP 4
		batch_rewards_to_go : torch.Tensor = self.compute_rewards_to_go(batch_rewards)

		# Log the episodic returns and episodic lengths in this batch.
		self.logger['batch_rewards'] = batch_rewards
		self.logger['batch_lengths'] = batch_lengths
		# Return the batch data
		return batch_obs, batch_actions, batch_log_probs, batch_rewards_to_go, batch_lengths
	

	def get_action(self, obs) -> tuple[np.ndarray, torch.Tensor]:
		"""
		Get an action and log probability of that action using Multivariate Normal Distribution
        Parameters:
            self
		Returns
			sampled action(numpy array): the chosen action 
			log probability of the sampled action(tensor): log probability of that chosen action
		"""
		logits = self.actor(obs)                 
		dist = Categorical(logits=logits)
		action = dist.sample()										# Sample an action from the distribution
		log_prob : torch.Tensor[float]	= dist.log_prob(action)		# get the log prob of the action 
		return action.item(), log_prob.detach()						# detach so action is numpy array not tensor, its okay for the log prob to be a tensor(why?)

	def compute_rewards_to_go(self, batch_rewards:List[List[float]] ) -> torch.Tensor:
		"""
		Computes the  total accumulated future rewards with discount
		[A1, B1, A2,B2,C2] -> rewards at step1 ep1, reward at step2 ep1, reward at step1 ep2 ...
        Parameters:
            self
			batch_rewards: immedatiate raw rewards
		Returns
			batch_rewards_to_go
		"""											
		batch_rewards_to_go :List[float] = []
		for ep_rewards in reversed(batch_rewards):
			discounted_reward = 0                # The discounted reward so far
			for reward in reversed(ep_rewards):
				discounted_reward = discounted_reward * self.gamma + reward
				batch_rewards_to_go.insert(0, discounted_reward)
		batch_rtgs = torch.tensor(batch_rewards_to_go, dtype=torch.float) 		# Convert the rewards-to-go into a tensor
		return batch_rtgs


	def evaluate(self, batch_obs:torch.Tensor, batch_acts:torch.Tensor) -> tuple[torch.Tensor,torch.Tensor] :
		"""
		Returns V(s), the value for each obs in batch_obs: this is a predicted value by our networks
		Parameters:
            self
			batch_obs: batch observations
		Returns
			V(s), the value for each obs in batch_obs, of dimenson (timesteps per batch)
		
		"""
		V = self.critic(batch_obs).flatten()  						# calls forward and returns a value V for each obs in batch_obs 
		#mean = self.actor(batch_obs)								# Query the actor network for a mean action.
																	# returns List of gaussian distribution ( see more later)
		#dist = MultivariateNormal(mean, self.cov_mat)				# Create our Multivariate Normal Distribution
		logits =  self.actor(batch_obs)
		dist   = Categorical(logits= logits)
		log_probs : torch.Tensor	= dist.log_prob(batch_acts)		# get the log prob of the action 
		return V, log_probs, dist.entropy()


	def _log_summary(self):
		"""
			Print to stdout what we've logged so far in the most recent batch.

			Parameters:
				None

			Return:
				None
		"""
		# Calculate logging values. I use a few python shortcuts to calculate each value
		# without explaining since it's not too important to PPO; feel free to look it over,
		# and if you have any questions you can email me (look at bottom of README)
		delta_t = self.logger['delta_t']
		self.logger['delta_t'] = time.time_ns()
		delta_t = (self.logger['delta_t'] - delta_t) / 1e9
		delta_t = str(round(delta_t, 2))

		t_so_far = self.logger['t_so_far']
		i_so_far = self.logger['i_so_far']
		avg_ep_lens = np.mean(self.logger['batch_lengths'])
		avg_ep_rews = np.mean([np.sum(ep_rews) for ep_rews in self.logger['batch_rewards']])
		avg_actor_loss = np.mean([losses.float().mean() for losses in self.logger['actor_losses']])

		# Round decimal places for more aesthetic logging messages
		avg_ep_lens = str(round(avg_ep_lens, 2))
		avg_ep_rews = str(round(avg_ep_rews, 2))
		avg_actor_loss = str(round(avg_actor_loss, 5))

		# Print logging statements
		print(flush=True)
		print(f"-------------------- Iteration #{i_so_far} --------------------", flush=True)
		print(f"Average Episodic Length: {avg_ep_lens}", flush=True)
		print(f"Average Episodic Return: {avg_ep_rews}", flush=True)
		print(f"Average Loss: {avg_actor_loss}", flush=True)
		print(f"Timesteps So Far: {t_so_far}", flush=True)
		print(f"Iteration took: {delta_t} secs", flush=True)
		print(f"------------------------------------------------------", flush=True)
		print(flush=True)

		# Reset batch-specific logging data
		self.logger['batch_lengths'] = []
		self.logger['batch_rewards'] = []
		self.logger['actor_losses'] = []