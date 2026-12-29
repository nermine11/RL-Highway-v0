import os
import pickle
from highway.DDQN.Config import TRAIN, FINETUNE, GAMMA, BATCH_SIZE, TARGET_UPDATE_FREQUENCY, LEARNING_RATE
from highway.DDQN.DDQN_trainer import DDQNTrainer
import torch
import optuna
import torch.optim as optim
from optuna.trial import Trial   
from highway.DDQN.DDQN_model import DDQN
from Replay_buffer import ReplayBuffer
import Config

class Optimizer:
    def __init__(self, env, main_network, target_network, replay_buffer, model_path:str, params_path='params.pkl'):
        """
        Initializes the components used for optimization
        Parameters:
            env: the environment in which the agent operates
            main_network: the main neural network that is being trained
            target_network: the target neural network used for stabilizing Q value estimates
            replay_buffer: buffer for storing and sampling experiences
            model_path: path to save/load the trained model
            params_path: paths to save/load the best hyperparameters
        """
        self.env = env
        self.main_network = main_network
        self.target_network = target_network
        self.replay_buffer = replay_buffer
        self.model_path = model_path
        self.params_path = params_path

    def objective(self, trial:Trial, n_episodes:int=200) -> float:
        """
        Suggests values for hyperparameters and trains the model with these values
        Parameters:
            trial: the environment in which the agent operates
            n_episodes: the number of episodes
        Returns 
            average reward after the training
        """
        lr = trial.suggest_loguniform('lr', 1e-5, 1e-1)                                                     # Suggests a learning rate within the range [1e-5, 1e-1].
        gamma = trial.suggest_uniform('gamma', 0.9, 0.999)                                                  # Suggests a discount factor within the range [0.9, 0.999]
        batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])                                 # Suggests a batch size from the specified list
        target_update_frequency = trial.suggest_categorical('target_update_frequency', [500, 1000, 2000])   # Suggests a target_update_frequency from the specified list        
       
        # Fresh networks :each trial starts from random weights
        state_dim  = self.env.observation_space.shape[0]
        action_dim = self.env.action_space.n
        main_network   = DDQN(state_dim, action_dim)
        target_network = DDQN(state_dim, action_dim)
        target_network.load_state_dict(main_network.state_dict())
        replay_buffer = ReplayBuffer(Config.BUFFER_SIZE)

        optimizer = optim.Adam(main_network.parameters(), lr=lr)                                       # optimize to adjust the learning rate 

        trainer = DDQNTrainer(self.env, main_network, target_network, optimizer, replay_buffer, 
                            gamma=gamma, batch_size=batch_size, 
                            target_update_frequency=target_update_frequency,
                            epsilon=Config.EPSILON)                                # Initializes the DDQNTrainer instance with the suggested hyperparameters
        reward = trainer.train(n_episodes, save=False)                                                      # Trains the loop for n_episodes and return average reward over all of em
        return reward

    def optimize(self, n_trials:int=100, save_params:bool=True) -> dict:
        """
        Optimizes the hyperparameters to improve the performance of the DDQN
        Parameters:
            n_trials: the number of trials
            save_params: whether or not to save the params in a file.
        Returns:
            (dict): the best parameters
        """
        # Load the parameters from the disk
        if not Config.TRAIN and os.path.isfile(self.params_path):
            with open(self.params_path, 'rb') as f:
                best_params = pickle.load(f)
            print("Loaded parameters from disk")
        # If fine tuning not required, use default parameters
        elif not Config.FINETUNE:
            best_params = {
                'lr':        Config.LEARNING_RATE,
                'gamma':     Config.GAMMA,
                'batch_size': Config.BATCH_SIZE,
                'target_update_frequency': Config.TARGET_UPDATE_FREQUENCY,
            }
        else:
            print("Optimizing hyperparameters")
            study = optuna.create_study(direction = 'maximize') # Optimizs the objective function, used to find the optimal combination of hyperparameters
            study.optimize(self.objective, n_trials = n_trials) # Runs the optimization for the specified number of trials
            best_params = study.best_params
            # Save the params
            if save_params:
                os.makedirs(os.path.dirname(self.params_path), exist_ok=True)   # create models/ if it don't exist
                with open(self.params_path, 'wb') as f:  #wb: open for writing in binary mode
                    pickle.dump(best_params, f)  # pickle converts em into a byte streal
                print("saved parameters to disk")
        return best_params

            


        
