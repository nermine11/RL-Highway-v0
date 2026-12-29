from collections import deque
import random

import numpy as np


class ReplayBuffer:
    def __init__(self, capacity:int) -> None:
        """
        Initialize a deque with a fixed capacity, that alows to append and pop items from both ends
        Parameters:
            self  
            capacity: the size of the buffer, if the buffer is full, adding a new experience will automatically remove the oldest one
        """
        self.buffer = deque(maxlen = capacity)

    # TODO: add the correct types for the parameters
    def push(self, state, action, reward:int, next_state, done: bool)-> None:
        """
        Add a new experience to the buffer
        Parameters:
            self  
            state: the current state
            action: the action taken by the agent
            reward: the reward received after taking the action
            next_state: the state the agent transitions to after taking the action
            done: a boolean indicating whether the episode has ended
        """
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size:int) -> tuple:
        """
        Randomly selects "batch_size" experiences from the buffer
        Parameters:
            self  
            batch_size: the number of selected experiences
        Returns:
            A tuple of 5 tuples for each of state, action, reward, next_state, done
        """
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size)) # Unpacks the list of experiences into a separate tuple for each of state, action, reward, next_state, done
        return (np.array(state), np.array(action), np.array(reward),
                    np.array(next_state), np.array(done))
    def __len__(self) -> int:
        """
        returns the current number of experiences stored in the buffer
        Parameters:
            self 
        Returns:
            number of experiences stored in the buffer
        """
        return len(self.buffer)



    