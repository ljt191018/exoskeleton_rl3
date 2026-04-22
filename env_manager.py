"""
Parallel Environment Manager for Human-Exoskeleton Training.
Manages multiple simulation instances for concurrent data collection.

Supports both:
- Custom 2D physics environment (environment.py)
- MyoSuite MuJoCo environments (myosuite_env.py)
"""

import numpy as np
from config import (
    NUM_AGENT, NUM_DOFS, NUM_MUSCLES, NUM_MUSCLE_RELATED_DOFS,
    ENV_BACKEND, MYOSUITE_ENV_NAME, MYOSUITE_EXO_RATIO
)


class EnvManager:
    """
    Manages multiple parallel Environment instances.
    
    Each agent runs an independent simulation, allowing concurrent
    trajectory collection for more efficient PPO training.
    
    Usage:
        # Auto-detects backend from config.ENV_BACKEND
        env = EnvManager(num_agents=16)
        
        # Or explicitly specify
        env = EnvManager(num_agents=16, backend='myosuite', env_name='myoLegWalk-v0')
    """
    
    def __init__(self, env_class=None, num_agents=None, backend=None, env_name=None,
                 exo_ratio=None, seed=None, **env_kwargs):
        """
        Args:
            env_class: Environment class (for custom backend, optional)
            num_agents: Number of parallel environments
            backend: 'custom' or 'myosuite' (defaults to config.ENV_BACKEND)
            env_name: MyoSuite environment name (defaults to config.MYOSUITE_ENV_NAME)
            exo_ratio: Exoskeleton assist ratio (defaults to config.MYOSUITE_EXO_RATIO)
            seed: Random seed
            **env_kwargs: Additional arguments passed to Environment constructor
        """
        # Resolve backend
        self.backend = backend or ENV_BACKEND
        self.num_agents = num_agents or NUM_AGENT
        self.seed = seed or 42
        self.env_kwargs = env_kwargs
        
        # Create environments based on backend
        if self.backend == 'myosuite':
            self.envs = self._create_myosuite_envs(
                env_name=env_name or MYOSUITE_ENV_NAME,
                exo_ratio=exo_ratio or MYOSUITE_EXO_RATIO
            )
        else:
            self.envs = self._create_custom_envs(env_class=env_class)
        
        # Cache dimensions from first environment
        self._cache_dimensions()
    
    def _create_myosuite_envs(self, env_name, exo_ratio):
        """Create MyoSuite environment instances."""
        from myosuite_env import MyoSuiteEnv
        
        envs = []
        for i in range(self.num_agents):
            env = MyoSuiteEnv(
                env_name=env_name,
                seed=self.seed + i * 100,
                exo_active=True,
                target_speed=1.25,
            )
            env.exo_assist_ratio = exo_ratio
            envs.append(env)
        return envs
    
    def _create_custom_envs(self, env_class=None):
        """Create custom 2D environment instances."""
        from environment import Environment
        
        env_class = env_class or Environment
        envs = []
        for i in range(self.num_agents):
            env = env_class(
                seed=self.seed + i * 100,
                **self.env_kwargs
            )
            envs.append(env)
        return envs
    
    def _cache_dimensions(self):
        """Extract and cache dimension info from first environment."""
        first = self.envs[0]
        
        if self.backend == 'myosuite':
            self.num_dofs = first.num_dofs
            self.num_muscles = first._num_muscles
            self.num_muscle_related_dofs = first.num_muscle_related_dofs
            self.num_human_states = first.num_human_states
            self.num_exo_states = first.num_exo_states
            self.num_human_actions = first.num_human_actions
            # num_exo_actions may differ from num_dofs (only assisted DoFs)
            self.num_exo_actions = getattr(first, 'num_exo_actions', first.num_dofs)
        else:
            self.num_dofs = NUM_DOFS
            self.num_muscles = NUM_MUSCLES
            self.num_muscle_related_dofs = NUM_MUSCLE_RELATED_DOFS
            self.num_human_states = getattr(first, 'NUM_HUMAN_STATES', 26)
            self.num_exo_states = getattr(first, 'NUM_EXO_STATES', 29)
            self.num_human_actions = NUM_DOFS
            self.num_exo_actions = NUM_DOFS
    
    def reset_all(self):
        """Reset all environments and return initial observations."""
        obs_list = []
        for env in self.envs:
            obs = env.reset()
            obs_list.append(obs)
        return obs_list
    
    def reset(self, agent_idx):
        """Reset a specific environment."""
        return self.envs[agent_idx].reset()
    
    def get_exo_observations(self):
        """
        Get exoskeleton observations from all environments.
        
        Returns:
            np.ndarray: Shape (num_agents, num_exo_states)
        """
        return np.stack([env.get_observations()['exo'] for env in self.envs], axis=0)
    
    def get_human_observations(self):
        """
        Get human observations from all environments.
        
        Returns:
            np.ndarray: Shape (num_agents, num_human_states)
        """
        return np.stack([env.get_observations()['human'] for env in self.envs], axis=0)
    
    def set_human_actions(self, actions):
        """
        Set human actions for all environments.
        
        Args:
            actions: np.ndarray of shape (num_agents, num_human_actions)
        """
        for i, env in enumerate(self.envs):
            env.set_human_actions(actions[i])
    
    def set_exo_actions(self, actions):
        """
        Set exoskeleton actions for all environments.
        
        Args:
            actions: np.ndarray of shape (num_agents, num_exo_actions)
        """
        for i, env in enumerate(self.envs):
            env.set_exo_actions(actions[i])
    
    def get_muscle_torques(self):
        """
        Get muscle torques from all environments.
        
        Returns:
            np.ndarray: Shape (num_agents, num_dofs)
        """
        return np.stack([env.get_muscle_torques() for env in self.envs], axis=0)
    
    def get_desired_torques_human(self):
        """
        Get desired human torques from all environments.
        
        Returns:
            np.ndarray: Shape (num_agents, num_dofs)
        """
        return np.stack([env.get_desired_torques_human() for env in self.envs], axis=0)
    
    def set_activation_levels(self, activations):
        """
        Set muscle activation levels for all environments.
        
        Args:
            activations: np.ndarray of shape (num_agents, num_muscles)
        """
        for i, env in enumerate(self.envs):
            env.set_activation_levels(activations[i])
    
    def steps(self):
        """
        Step all environments forward.
        
        Returns:
            list of dict: [{'exo_reward': r, 'human_reward': r, 'done': bool}, ...]
        """
        results = []
        for env in self.envs:
            result = env.steps()
            results.append(result)
        return results
    
    def get_exo_reward(self, agent_idx):
        """Get exoskeleton reward for a specific agent."""
        return self.envs[agent_idx].get_exo_reward()
    
    def get_human_reward(self, agent_idx):
        """Get human reward for a specific agent."""
        return self.envs[agent_idx].get_human_reward()
    
    def is_end_of_episode(self, agent_idx):
        """Check if specific agent's episode has ended."""
        return self.envs[agent_idx].is_end_of_episode()
    
    def get_muscle_tuples(self):
        """
        Get muscle training tuples from all environments.
        
        Returns:
            list of list: One list of tuples per environment
        """
        all_tuples = []
        for env in self.envs:
            tuples = env.get_muscle_tuples()
            all_tuples.append(tuples)
        return all_tuples
    
    def close(self):
        """Close all environments."""
        for env in self.envs:
            if hasattr(env, 'close'):
                env.close()
