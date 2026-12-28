import torch
from torch import nn
import torch.nn.functional as F
import numpy as np



class FeedForwardNN(nn.Module):
    def __init__(self,in_dim:int, out_dim:int) -> None:
        """
        Defines a neural network with three fully connected layers. The input layer receives the state representation,
        the hidden layers process this information through linear transformations and ReLU activation functions,
        and the output layer produces the Q-values for each possible action.
        Parameters:
            in_dim  : number of features in a state
            out_dim : number of possible actions for each state
        """
        super(FeedForwardNN, self).__init__()
        self.fc1 = nn.Linear(in_dim, 64) # First layer, takes in the input state dimension(number of features in a state) and maps it to 128 neurons
        self.fc2 = nn.Linear(64, 64)  # second layer, takes the 128 neurons from the first layer and maps them to another 128 neurons
        self.fc3 = nn.Linear(64, out_dim) # third layer, takes 128 neurons from the second layer and maps them to the action dimension( nb of possible actions)

    def forward(self, obs):
        """
        Defines how data flows throught the network
        Parameters:
            self  
            obs: input data , a tensor of [1, dim_in]
        Returns:
            the final Q values for each action, a tensor of the Q values for each action taken from the state
        """
        # Convert observation to tensor if it's a numpy array
        if isinstance(obs, np.ndarray):
            obs = torch.tensor(obs, dtype=torch.float)
        # ReLU is an activation function that transforms its input into an output
        activation1 = torch.relu(self.fc1(obs))                 # x is passed through the first layer self.fc1 and RelU
        activation2 = torch.relu(self.fc2(activation1))         # output from the first layer is passed through the second layer and relu
        output = self.fc3(activation2)                          # output from the second layer is passed through the thirs layer and no relu
        return output

