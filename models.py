"""
Neural network architectures for the exoskeleton, human, and muscle models.
Implements actor-critic networks with Gaussian policies for PPO.
"""

import torch
import torch.nn as nn
import numpy as np
from config import (
    NUM_EXO_STATES, NUM_EXO_ACTIONS, NUM_HUMAN_STATES, NUM_HUMAN_ACTIONS,
    NUM_MUSCLE_RELATED_DOFS, NUM_DOFS, NUM_MUSCLES,
    MUSCLE_NUM_H1, MUSCLE_NUM_H2, MUSCLE_NUM_H3,
    EXO_NUM_H1, EXO_NUM_H2, HUMAN_NUM_H1, HUMAN_NUM_H2,
    DEVICE
)

# ==============================================================================
# Muscle Network: Maps desired torques to muscle activations
# ==============================================================================
class MuscleNN(nn.Module):
    """
    Muscle activation network.
    
    Input:  muscle-related joint torques + desired joint torques
    Output: muscle activation levels (0 to 1, via ReLU)
    
    Architecture:
        FC(input_dim, 1024) -> LeakyReLU(0.2)
        FC(1024, 512) -> LeakyReLU(0.2)
        FC(512, 512) -> LeakyReLU(0.2)
        FC(512, num_muscles) -> Tanh -> ReLU
    """
    def __init__(self, num_total_muscle_related_dofs, num_dofs, num_muscles):
        """
        Args:
            num_total_muscle_related_dofs: Number of muscle-related DoFs
            num_dofs: Total joint DoFs
            num_muscles: Number of muscles
        """
        super(MuscleNN, self).__init__()
        self.num_total_muscle_related_dofs = num_total_muscle_related_dofs
        self.num_dofs = num_dofs
        self.num_muscles = num_muscles
        
        input_dim = num_total_muscle_related_dofs + num_dofs
        
        self.fc = nn.Sequential(
            nn.Linear(input_dim, MUSCLE_NUM_H1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(MUSCLE_NUM_H1, MUSCLE_NUM_H2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(MUSCLE_NUM_H2, MUSCLE_NUM_H3),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(MUSCLE_NUM_H3, num_muscles),
            nn.Tanh(),  # Bound output to [-1, 1]
        )
        
        # Standardization parameters for inputs
        self.std_muscle_tau = torch.full((num_total_muscle_related_dofs,), 200.0, device=DEVICE)
        self.std_tau = torch.full((num_dofs,), 200.0, device=DEVICE)
        
        self.to(DEVICE)
    
    def forward(self, muscle_tau, tau):
        """
        Forward pass to compute muscle activations.
        
        Args:
            muscle_tau: Current muscle-related joint torques, shape (batch, num_muscle_related_dofs)
            tau: Desired joint torques, shape (batch, num_dofs)
            
        Returns:
            torch.Tensor: Muscle activations, shape (batch, num_muscles), values in [0, 1]
        """
        # Normalize inputs
        muscle_tau = muscle_tau / self.std_muscle_tau
        tau = tau / self.std_tau
        
        # Concatenate and pass through network
        x = torch.cat([muscle_tau, tau], dim=-1)
        out = self.fc(x)
        
        # Ensure non-negative activation via ReLU
        # Note: Tanh outputs [-1,1], ReLU maps negative to 0, positive preserved
        return nn.ReLU()(out)
    
    def get_activation(self, muscle_tau, tau):
        """
        Get muscle activation for a single state (numpy interface).
        
        Args:
            muscle_tau: np.ndarray of shape (num_muscle_related_dofs,)
            tau: np.ndarray of shape (num_dofs,)
            
        Returns:
            np.ndarray: Muscle activations, shape (num_muscles,)
        """
        self.eval()
        with torch.no_grad():
            mt = torch.tensor(muscle_tau, dtype=torch.float32, device=DEVICE).reshape(1, -1)
            t = torch.tensor(tau, dtype=torch.float32, device=DEVICE).reshape(1, -1)
            act = self.forward(mt, t)
        return act.cpu().numpy().flatten()


# ==============================================================================
# Exoskeleton Policy-Value Network (Actor-Critic)
# ==============================================================================
class SimulationExoNN(nn.Module):
    """
    Exoskeleton actor-critic network with Gaussian policy.
    
    Architecture:
        Policy (Actor):  state -> FC(128) -> ReLU -> FC(64) -> ReLU -> FC(num_actions)
        Value (Critic):  state -> FC(128) -> ReLU -> FC(64) -> ReLU -> FC(1)
    
    Policy outputs mean of a diagonal Gaussian; log_std is a learnable parameter.
    """
    def __init__(self, num_states, num_actions):
        """
        Args:
            num_states: Dimension of observation space
            num_actions: Dimension of action space
        """
        super(SimulationExoNN, self).__init__()
        self.num_states = num_states
        self.num_actions = num_actions
        
        # Policy network (Actor)
        self.policy = nn.Sequential(
            nn.Linear(num_states, EXO_NUM_H1),
            nn.ReLU(),
            nn.Linear(EXO_NUM_H1, EXO_NUM_H2),
            nn.ReLU(),
            nn.Linear(EXO_NUM_H2, num_actions)
        )
        
        # Value network (Critic)
        self.value = nn.Sequential(
            nn.Linear(num_states, EXO_NUM_H1),
            nn.ReLU(),
            nn.Linear(EXO_NUM_H1, EXO_NUM_H2),
            nn.ReLU(),
            nn.Linear(EXO_NUM_H2, 1)
        )
        
        # Learnable log standard deviation for policy
        self.log_std = nn.Parameter(torch.zeros(num_actions))
        
        self.to(DEVICE)
    
    def forward(self, x):
        """
        Forward pass returning action distribution and value estimate.
        
        Args:
            x: State tensor, shape (batch, num_states)
            
        Returns:
            tuple: (dist, value)
                dist: torch.distributions.Normal (mean from policy, std from log_std)
                value: torch.Tensor of shape (batch, 1)
        """
        mean = self.policy(x)
        std = self.log_std.exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        value = self.value(x)
        return dist, value
    
    def get_action(self, state, deterministic=False):
        """
        Sample or get deterministic action for a single state.
        
        Args:
            state: np.ndarray of shape (num_states,)
            deterministic: If True, return mean action; else sample
            
        Returns:
            np.ndarray: Action of shape (num_actions,)
        """
        self.eval()
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            dist, _ = self.forward(s)
            if deterministic:
                action = dist.mean
            else:
                action = dist.sample()
        return action.cpu().numpy().flatten()
    
    def evaluate(self, state, action):
        """
        Evaluate log probability and value for a given state-action pair.
        
        Args:
            state: torch.Tensor of shape (batch, num_states)
            action: torch.Tensor of shape (batch, num_actions)
            
        Returns:
            tuple: (log_prob, value, entropy)
        """
        dist, value = self.forward(state)
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_prob, value, entropy


# ==============================================================================
# Human Policy-Value Network (Actor-Critic)
# ==============================================================================
class SimulationHumanNN(nn.Module):
    """
    Human actor-critic network with Gaussian policy.
    
    Architecture (wider than exoskeleton):
        Policy (Actor):  state -> FC(256) -> ReLU -> FC(256) -> ReLU -> FC(num_actions)
        Value (Critic):  state -> FC(256) -> ReLU -> FC(256) -> ReLU -> FC(1)
    
    Policy outputs mean of a diagonal Gaussian; log_std is a learnable parameter.
    """
    def __init__(self, num_states, num_actions):
        """
        Args:
            num_states: Dimension of observation space
            num_actions: Dimension of action space
        """
        super(SimulationHumanNN, self).__init__()
        self.num_states = num_states
        self.num_actions = num_actions
        
        # Policy network (Actor)
        self.policy = nn.Sequential(
            nn.Linear(num_states, HUMAN_NUM_H1),
            nn.ReLU(),
            nn.Linear(HUMAN_NUM_H1, HUMAN_NUM_H2),
            nn.ReLU(),
            nn.Linear(HUMAN_NUM_H2, num_actions)
        )
        
        # Value network (Critic)
        self.value = nn.Sequential(
            nn.Linear(num_states, HUMAN_NUM_H1),
            nn.ReLU(),
            nn.Linear(HUMAN_NUM_H1, HUMAN_NUM_H2),
            nn.ReLU(),
            nn.Linear(HUMAN_NUM_H2, 1)
        )
        
        # Learnable log standard deviation for policy
        self.log_std = nn.Parameter(torch.zeros(num_actions))
        
        self.to(DEVICE)
    
    def forward(self, x):
        """
        Forward pass returning action distribution and value estimate.
        
        Args:
            x: State tensor, shape (batch, num_states)
            
        Returns:
            tuple: (dist, value)
                dist: torch.distributions.Normal
                value: torch.Tensor of shape (batch, 1)
        """
        mean = self.policy(x)
        std = self.log_std.exp().expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        value = self.value(x)
        return dist, value
    
    def get_action(self, state, deterministic=False):
        """
        Sample or get deterministic action for a single state.
        
        Args:
            state: np.ndarray of shape (num_states,)
            deterministic: If True, return mean action; else sample
            
        Returns:
            np.ndarray: Action of shape (num_actions,)
        """
        self.eval()
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            dist, _ = self.forward(s)
            if deterministic:
                action = dist.mean
            else:
                action = dist.sample()
        return action.cpu().numpy().flatten()
    
    def evaluate(self, state, action):
        """
        Evaluate log probability and value for a given state-action pair.
        
        Args:
            state: torch.Tensor of shape (batch, num_states)
            action: torch.Tensor of shape (batch, num_actions)
            
        Returns:
            tuple: (log_prob, value, entropy)
        """
        dist, value = self.forward(state)
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_prob, value, entropy


# ==============================================================================
# Model Factory
# ==============================================================================
def create_models():
    """
    Create all three neural networks.
    
    Returns:
        tuple: (exo_model, human_model, muscle_model)
    """
    exo_model = SimulationExoNN(NUM_EXO_STATES, NUM_EXO_ACTIONS)
    human_model = SimulationHumanNN(NUM_HUMAN_STATES, NUM_HUMAN_ACTIONS)
    muscle_model = MuscleNN(NUM_MUSCLE_RELATED_DOFS, NUM_DOFS, NUM_MUSCLES)
    return exo_model, human_model, muscle_model
