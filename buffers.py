"""
Replay Buffer and Episode Buffer implementations for PPO training.
Supports three parallel agents: Exoskeleton, Human, and Muscle.
"""

import numpy as np
import torch
from collections import deque, namedtuple
from config import (
    REPLAY_BUFFER_SIZE, NUM_HUMAN_STATES, NUM_HUMAN_ACTIONS,
    NUM_EXO_STATES, NUM_EXO_ACTIONS, NUM_MUSCLE_RELATED_DOFS, NUM_DOFS, NUM_MUSCLES
)

# ==============================================================================
# Trajectory Field Definitions
# ==============================================================================
# Exoskeleton trajectory fields
TRAJECTORY_FIELDS_EXO = [
    'state',    # State of the exoskeleton agent
    'action',   # Action taken by the exoskeleton
    'reward',   # Reward for the exoskeleton
    'value',    # Value function estimate
    'logprob',  # Log probability of the action
    'td',       # TD target for value function
    'gae',      # GAE advantage estimate
]

# Human trajectory fields
TRAJECTORY_FIELDS_HUMAN = [
    'state',    # State of the human agent
    'action',   # Action taken by the human
    'reward',   # Reward for the human
    'value',    # Value function estimate
    'logprob',  # Log probability of the action
    'td',       # TD target for value function
    'gae',      # GAE advantage estimate
]

# Muscle trajectory fields
TRAJECTORY_FIELDS_MUSCLES = [
    'JtA',      # Muscle Jacobian transpose * moment arm
    'tau_des',  # Desired torque from human network
    'L',        # Muscle length Jacobian
    'b',        # Muscle bias term (passive force)
    'activation',  # Predicted activation (for logging)
]

# ==============================================================================
# Episode Buffer
# ==============================================================================
class EpisodeBuffer:
    """
    Collects transitions for a single episode.
    Stores paired exoskeleton + human transitions, plus muscle tuples.
    """
    def __init__(self):
        self.clear()
    
    def clear(self):
        """Reset all stored transitions."""
        self.exo_states = []
        self.exo_actions = []
        self.exo_rewards = []
        self.exo_values = []
        self.exo_logprobs = []
        
        self.human_states = []
        self.human_actions = []
        self.human_rewards = []
        self.human_values = []
        self.human_logprobs = []
        
        self.muscle_tuples = []  # List of (JtA, tau_des, L, b)
        
        self.total_reward_exo = 0.0
        self.total_reward_human = 0.0
        self.length = 0
    
    def push(self, exo_state, exo_action, exo_reward, exo_value, exo_logprob,
             human_state, human_action, human_reward, human_value, human_logprob,
             muscle_tuple=None):
        """
        Store a single combined transition.
        
        Args:
            exo_state: Exoskeleton observation
            exo_action: Exoskeleton action
            exo_reward: Exoskeleton reward
            exo_value: Exoskeleton value estimate
            exo_logprob: Exoskeleton action log-probability
            human_state: Human observation
            human_action: Human action
            human_reward: Human reward
            human_value: Human value estimate
            human_logprob: Human action log-probability
            muscle_tuple: Optional (JtA, tau_des, L, b) for muscle network
        """
        self.exo_states.append(exo_state)
        self.exo_actions.append(exo_action)
        self.exo_rewards.append(exo_reward)
        self.exo_values.append(exo_value)
        self.exo_logprobs.append(exo_logprob)
        
        self.human_states.append(human_state)
        self.human_actions.append(human_action)
        self.human_rewards.append(human_reward)
        self.human_values.append(human_value)
        self.human_logprobs.append(human_logprob)
        
        if muscle_tuple is not None:
            self.muscle_tuples.append(muscle_tuple)
        
        self.total_reward_exo += exo_reward
        self.total_reward_human += human_reward
        self.length += 1
    
    def get_data(self):
        """
        Return all episode data as a dictionary.
        
        Returns:
            dict with keys: exo_states, exo_actions, exo_rewards, exo_values, exo_logprobs,
                           human_states, human_actions, human_rewards, human_values, human_logprobs,
                           muscle_tuples, length, total_reward_exo, total_reward_human
        """
        return {
            'exo_states': np.array(self.exo_states, dtype=np.float32),
            'exo_actions': np.array(self.exo_actions, dtype=np.float32),
            'exo_rewards': np.array(self.exo_rewards, dtype=np.float32),
            'exo_values': np.array(self.exo_values, dtype=np.float32),
            'exo_logprobs': np.array(self.exo_logprobs, dtype=np.float32),
            'human_states': np.array(self.human_states, dtype=np.float32),
            'human_actions': np.array(self.human_actions, dtype=np.float32),
            'human_rewards': np.array(self.human_rewards, dtype=np.float32),
            'human_values': np.array(self.human_values, dtype=np.float32),
            'human_logprobs': np.array(self.human_logprobs, dtype=np.float32),
            'muscle_tuples': self.muscle_tuples,
            'length': self.length,
            'total_reward_exo': self.total_reward_exo,
            'total_reward_human': self.total_reward_human,
        }


# ==============================================================================
# Replay Buffer
# ==============================================================================
class ReplayBuffer:
    """
    Fixed-size replay buffer for PPO training.
    Stores transitions and supports batched sampling.
    """
    def __init__(self, capacity, fields):
        """
        Args:
            capacity: Maximum number of transitions to store
            fields: List of field names for this buffer
        """
        self.capacity = capacity
        self.fields = fields
        self.buffer = {field: [] for field in fields}
        self.position = 0
        self.size = 0
    
    def push(self, **kwargs):
        """
        Add a single transition to the buffer.
        
        Args:
            **kwargs: Key-value pairs matching the buffer fields
        """
        for key, value in kwargs.items():
            if key not in self.buffer:
                raise KeyError(f"Unknown field '{key}'. Available: {self.fields}")
            
            if self.size < self.capacity:
                self.buffer[key].append(value)
            else:
                idx = self.position % self.capacity
                self.buffer[key][idx] = value
        
        if self.size < self.capacity:
            self.size += 1
        self.position += 1
    
    def push_batch(self, **kwargs):
        """
        Add a batch of transitions at once.
        
        Args:
            **kwargs: Arrays of shape (batch_size, ...) for each field
        """
        batch_size = len(list(kwargs.values())[0])
        
        for i in range(batch_size):
            transition = {key: value[i] for key, value in kwargs.items()}
            self.push(**transition)
    
    def sample(self, batch_size):
        """
        Randomly sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            dict: Batched transitions as numpy arrays
        """
        if self.size == 0:
            raise ValueError("Buffer is empty, cannot sample.")
        
        indices = np.random.choice(self.size, min(batch_size, self.size), replace=False)
        
        batch = {}
        for field in self.fields:
            items = [self.buffer[field][i] for i in indices]
            # Handle scalar values by stacking
            if np.isscalar(items[0]):
                batch[field] = np.array(items, dtype=np.float32)
            else:
                batch[field] = np.array(items, dtype=np.float32)
        
        return batch
    
    def get_all(self):
        """
        Return all transitions in the buffer.
        
        Returns:
            dict: All transitions as numpy arrays
        """
        batch = {}
        for field in self.fields:
            if self.size == 0:
                batch[field] = np.array([], dtype=np.float32)
            else:
                items = self.buffer[field][:self.size]
                if len(items) > 0 and np.isscalar(items[0]):
                    batch[field] = np.array(items, dtype=np.float32)
                else:
                    batch[field] = np.array(items, dtype=np.float32)
        return batch
    
    def clear(self):
        """Clear all stored transitions."""
        self.buffer = {field: [] for field in self.fields}
        self.position = 0
        self.size = 0
    
    def __len__(self):
        return self.size


# ==============================================================================
# Convenience: Create buffers for all three agents
# ==============================================================================
def create_buffers():
    """
    Create replay buffers for exoskeleton, human, and muscle.
    
    Returns:
        tuple: (exo_buffer, human_buffer, muscle_buffer)
    """
    exo_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE, TRAJECTORY_FIELDS_EXO)
    human_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE, TRAJECTORY_FIELDS_HUMAN)
    muscle_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE, TRAJECTORY_FIELDS_MUSCLES)
    return exo_buffer, human_buffer, muscle_buffer
