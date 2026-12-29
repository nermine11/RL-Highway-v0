import os
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import optuna

# https://web.archive.org/web/20260605090328/https://towardsdatascience.com/reinforcement-learning-from-scratch-deep-q-networks-0a8d33ce165b/


class DDQN(nn.Module):
    def __init__(self, state_dim:int, action_dim:int)-> None:
        """
        Defines a neural network with three fully connected layers. The input layer receives the state representation,
        the hidden layers process this information through linear transformations and ReLU activation functions,
        and the output layer produces the Q-values for each possible action.
        Parameters:
            state_dim  : number of features in a state
            action_dim : number of possible actions for each state
        """

        super(DDQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128) # First layer, takes in the input state dimension(number of features in a state) and maps it to 128 neurons
        self.fc2 = nn.Linear(128, 128)  # second layer, takes the 128 neurons from the first layer and maps them to another 128 neurons
        self.fc3 = nn.Linear(128, action_dim) # third layer, takes 128 neurons from the second layer and maps them to the action dimension( nb of possible actions)

    def forward(self, x):
        """
        Defines how data flows throught the network
        Parameters:
            self  
            x: input data , a tensor of [1, dim_in]
        Returns:
            the final Q values for each action, a tensor of the Q values for each action taken from the state
        
        """
        # ReLU is an activation function that transforms its input into an output
        x = torch.relu(self.fc1(x))   # x is passed through the first layer self.fc1 and RelU
        x = torch.relu(self.fc2(x))   # output from the first layer is passed through the second layer and relu
        x = self.fc3(x)               # output from the second layer is passed through the thirs layer and no relu
        return x


