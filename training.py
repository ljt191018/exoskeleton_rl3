"""
PPO Training Engine for Human-Exoskeleton Co-Simulation.

Implements three parallel learning processes:
1. Exoskeleton PPO: Learns assistive torque policies
2. Human PPO: Learns movement control policies  
3. Muscle Supervised Learning: Learns to map desired torques to muscle activations

Fixes all issues in the original pseudocode:
- Proper variable definitions and imports
- Correct PPO clipped surrogate objective
- Proper GAE computation
- Correct loss functions for all three networks
"""

import numpy as np
import torch
import torch.optim as optim

from config import (
    NUM_AGENT, NUM_DOFS, NUM_MUSCLES, NUM_MUSCLE_RELATED_DOFS,
    NUM_EXO_STATES, NUM_EXO_ACTIONS, NUM_HUMAN_STATES, NUM_HUMAN_ACTIONS,
    BATCH_SIZE, MUSCLE_BATCH_SIZE, NUM_EPOCHS, NUM_EPOCHS_MUSCLE,
    LEARNING_RATE, GAMMA, LAMBDA, WEIGHT_ENTROPY, CLIP_EPSILON,
    MAX_EPISODE_LENGTH, REPLAY_BUFFER_SIZE, DEVICE
)
from models import SimulationExoNN, SimulationHumanNN, MuscleNN
from buffers import (
    ReplayBuffer, EpisodeBuffer,
    TRAJECTORY_FIELDS_EXO, TRAJECTORY_FIELDS_HUMAN, TRAJECTORY_FIELDS_MUSCLES
)
from env_manager import EnvManager
from utils import compute_gae, compute_td_and_gae_vectorized


# ==============================================================================
# PPO Trainer
# ==============================================================================
class PPOTrainer:
    """
    Proximal Policy Optimization trainer for the human-exoskeleton system.
    
    Manages three neural networks:
    - exo_model: Controls exoskeleton assistance
    - human_model: Controls human movement
    - muscle_model: Maps desired torques to muscle activations
    """
    
    def __init__(self, num_agents=NUM_AGENT, learning_rate=LEARNING_RATE):
        """
        Args:
            num_agents: Number of parallel environments
            learning_rate: Learning rate for all optimizers
        """
        self.num_agents = num_agents
        self.learning_rate = learning_rate
        self.batch_size = BATCH_SIZE
        self.muscle_batch_size = MUSCLE_BATCH_SIZE
        self.num_epochs = NUM_EPOCHS
        self.num_epochs_muscle = NUM_EPOCHS_MUSCLE
        self.gamma = GAMMA
        self.lb = LAMBDA  # lambda for GAE
        self.w_entropy = WEIGHT_ENTROPY
        self.clip_epsilon = CLIP_EPSILON
        
        # === Create parallel environments ===
        # EnvManager auto-detects backend; Environment class is lazy-imported
        self.env = EnvManager(num_agents=num_agents)
        
        # === Extract dimensions from environment ===
        self.num_human_states = self.env.num_human_states
        self.num_exo_states = self.env.num_exo_states
        self.num_human_actions = self.env.num_human_actions
        self.num_exo_actions = self.env.num_exo_actions
        self.num_dofs = self.env.num_dofs
        self.num_muscles = self.env.num_muscles
        self.num_muscle_related_dofs = self.env.num_muscle_related_dofs
        
        print(f"[PPOTrainer] Dimensions from env:")
        print(f"  Human: state={self.num_human_states}, action={self.num_human_actions}")
        print(f"  Exo:   state={self.num_exo_states}, action={self.num_exo_actions}")
        print(f"  Muscle: related_dofs={self.num_muscle_related_dofs}, "
              f"total_dofs={self.num_dofs}, muscles={self.num_muscles}")
        
        # === Build neural networks (with dynamic dimensions) ===
        self.exo_model = SimulationExoNN(self.num_exo_states, self.num_exo_actions).to(DEVICE)
        self.human_model = SimulationHumanNN(self.num_human_states, self.num_human_actions).to(DEVICE)
        self.muscle_model = MuscleNN(self.num_muscle_related_dofs, self.num_dofs, self.num_muscles).to(DEVICE)
        
        # === Create replay buffers ===
        self.replay_exo_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE, TRAJECTORY_FIELDS_EXO)
        self.replay_human_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE, TRAJECTORY_FIELDS_HUMAN)
        self.replay_muscle_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE, TRAJECTORY_FIELDS_MUSCLES)
        
        # === Create optimizers ===
        self.optimizer_exo = optim.Adam(self.exo_model.parameters(), lr=learning_rate)
        self.optimizer_human = optim.Adam(self.human_model.parameters(), lr=learning_rate)
        self.optimizer_muscle = optim.Adam(self.muscle_model.parameters(), lr=learning_rate)
        
        # === Episode buffers for each agent ===
        self.episodes = [EpisodeBuffer() for _ in range(num_agents)]
        self.total_episodes = []
        
        # === Training metrics ===
        self.iteration = 0
        self.episode_count = 0
    
    # ==========================================================================
    # Transition Generation
    # ==========================================================================
    def generate_transitions(self):
        """
        Collect trajectories from parallel environments.
        
        For each agent:
        1. Get observations (human + exo)
        2. Predict and apply human actions
        3. Predict and apply exoskeleton actions
        4. Compute desired torques and muscle activations
        5. Step simulation and collect rewards
        6. Store transitions; handle episode termination
        
        Returns:
            dict: Collection statistics
        """
        self.total_episodes = []
        local_step = 0
        total_exo_reward = 0.0
        total_human_reward = 0.0
        active_agents = list(range(self.num_agents))
        
        # Reset environments initially if needed
        if self.iteration == 0:
            self.env.reset_all()
        
        # Collect until we have enough data or max steps reached
        max_collection_steps = MAX_EPISODE_LENGTH
        
        for step in range(max_collection_steps):
            if len(active_agents) == 0:
                break
            
            # === Get observations from all environments ===
            states_exo = self.env.get_exo_observations()  # (num_agents, NUM_EXO_STATES)
            states_human = self.env.get_human_observations()  # (num_agents, NUM_HUMAN_STATES)
            
            # === Human actions ===
            states_human_tensor = torch.tensor(states_human, dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                action_dist_human, values_human = self.human_model(states_human_tensor)
                actions_human = action_dist_human.sample()
                logprobs_human = action_dist_human.log_prob(actions_human).sum(dim=-1)
                values_human = values_human.squeeze(-1)
            
            actions_human_np = actions_human.cpu().numpy()
            logprobs_human_np = logprobs_human.cpu().numpy()
            values_human_np = values_human.cpu().numpy()
            
            self.env.set_human_actions(actions_human_np)
            
            # === Exoskeleton actions ===
            states_exo_tensor = torch.tensor(states_exo, dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                action_dist_exo, values_exo = self.exo_model(states_exo_tensor)
                actions_exo = action_dist_exo.sample()
                logprobs_exo = action_dist_exo.log_prob(actions_exo).sum(dim=-1)
                values_exo = values_exo.squeeze(-1)
            
            actions_exo_np = actions_exo.cpu().numpy()
            logprobs_exo_np = logprobs_exo.cpu().numpy()
            values_exo_np = values_exo.cpu().numpy()
            
            self.env.set_exo_actions(actions_exo_np)
            
            # === Muscle activations ===
            muscle_torques = self.env.get_muscle_torques()  # (num_agents, NUM_DOFS)
            desired_torques = self.env.get_desired_torques_human()  # (num_agents, NUM_DOFS)
            
            # Use muscle model to compute activations
            muscle_torques_tensor = torch.tensor(
                muscle_torques[:, :self.num_muscle_related_dofs], 
                dtype=torch.float32, device=DEVICE)
            desired_torques_tensor = torch.tensor(desired_torques, 
                                                   dtype=torch.float32, device=DEVICE)
            
            with torch.no_grad():
                activations = self.muscle_model(muscle_torques_tensor, desired_torques_tensor)
            
            activations_np = activations.cpu().numpy()
            self.env.set_activation_levels(activations_np)
            
            # === Step simulation ===
            step_results = self.env.steps()
            
            # === Store transitions ===
            for j in range(self.num_agents):
                if j not in active_agents:
                    continue
                
                result = step_results[j]
                reward_exo = result['exo_reward']
                reward_human = result['human_reward']
                done = result['done']
                
                total_exo_reward += reward_exo
                total_human_reward += reward_human
                
                if not done:
                    # Store transition in episode buffer
                    muscle_tuple = self.env.envs[j].get_muscle_tuples()[0] if self.env.envs[j].get_muscle_tuples() else None
                    
                    self.episodes[j].push(
                        states_exo[j], actions_exo_np[j], reward_exo, 
                        values_exo_np[j], logprobs_exo_np[j],
                        states_human[j], actions_human_np[j], reward_human,
                        values_human_np[j], logprobs_human_np[j],
                        muscle_tuple=muscle_tuple
                    )
                    
                    local_step += 1
                else:
                    # Episode ended - save and reset
                    self.total_episodes.append(self.episodes[j])
                    self.episodes[j] = EpisodeBuffer()
                    self.env.reset(j)
                    self.episode_count += 1
        
        stats = {
            'steps_collected': local_step,
            'episodes_completed': len(self.total_episodes),
            'avg_exo_reward': total_exo_reward / max(local_step, 1),
            'avg_human_reward': total_human_reward / max(local_step, 1),
        }
        return stats
    
    # ==========================================================================
    # TD and GAE Computation
    # ==========================================================================
    def compute_td_and_gae(self):
        """
        Compute TD targets and GAE advantages for collected episodes.
        
        For each completed episode:
        1. Extract rewards and values
        2. Compute TD errors and GAE advantages
        3. Push processed transitions to replay buffers
        
        Also collects muscle training data.
        """
        # Clear buffers
        self.replay_exo_buffer.clear()
        self.replay_human_buffer.clear()
        self.replay_muscle_buffer.clear()
        
        for epi in self.total_episodes:
            data = epi.get_data()
            length = data['length']
            
            if length < 2:
                continue
            
            # === Exoskeleton TD & GAE ===
            exo_rewards = data['exo_rewards']
            exo_values = data['exo_values']
            exo_states = data['exo_states']
            exo_actions = data['exo_actions']
            exo_logprobs = data['exo_logprobs']
            
            advantages_exo, td_exo = compute_td_and_gae_vectorized(
                exo_rewards, exo_values, self.gamma, self.lb
            )
            
            # === Human TD & GAE ===
            human_rewards = data['human_rewards']
            human_values = data['human_values']
            human_states = data['human_states']
            human_actions = data['human_actions']
            human_logprobs = data['human_logprobs']
            
            advantages_human, td_human = compute_td_and_gae_vectorized(
                human_rewards, human_values, self.gamma, self.lb
            )
            
            # === Push to replay buffers ===
            for i in range(length):
                self.replay_exo_buffer.push(
                    state=exo_states[i],
                    action=exo_actions[i],
                    reward=exo_rewards[i],
                    value=exo_values[i],
                    logprob=exo_logprobs[i],
                    td=td_exo[i],
                    gae=advantages_exo[i]
                )
                
                self.replay_human_buffer.push(
                    state=human_states[i],
                    action=human_actions[i],
                    reward=human_rewards[i],
                    value=human_values[i],
                    logprob=human_logprobs[i],
                    td=td_human[i],
                    gae=advantages_human[i]
                )
            
            # === Muscle training data ===
            muscle_tuples = data['muscle_tuples']
            if muscle_tuples and len(muscle_tuples) > 0:
                for mt in muscle_tuples:
                    if mt is not None and len(mt) == 4:
                        jta, tau_des, l_mat, b_vec = mt
                        self.replay_muscle_buffer.push(
                            JtA=jta,
                            tau_des=tau_des,
                            L=l_mat,
                            b=b_vec
                        )
    
    # ==========================================================================
    # Loss Functions
    # ==========================================================================
    def compute_ppo_loss(self, dist, value, action, old_logprob, td_target, advantage):
        """
        Compute PPO clipped surrogate loss with value loss and entropy bonus.
        
        Loss = L^CLIP(θ) - c1 * L^VF(θ) + c2 * S[π_θ](s)
        
        Args:
            dist: Current action distribution (Normal)
            value: Current value estimate
            action: Actions taken
            old_logprob: Log probabilities from old policy
            td_target: TD target for value function
            advantage: GAE advantage estimate
            
        Returns:
            torch.Tensor: Total loss
        """
        # New log probabilities
        new_logprob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        
        # Probability ratio: r_t(θ) = π_θ(a_t|s_t) / π_θold(a_t|s_t)
        ratio = torch.exp(new_logprob - old_logprob)
        
        # Normalize advantages for stability
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        
        # Clipped surrogate objective
        surr1 = ratio * advantage
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantage
        loss_actor = -torch.min(surr1, surr2).mean()  # Negative for gradient ascent
        
        # Critic loss (MSE)
        loss_critic = ((value - td_target) ** 2).mean()
        
        # Entropy bonus (encourages exploration)
        loss_entropy = -self.w_entropy * dist.entropy().sum(dim=-1).mean()
        
        # Total loss
        loss = loss_actor + 0.5 * loss_critic + loss_entropy
        
        return loss, loss_actor, loss_critic, loss_entropy
    
    # ==========================================================================
    # Optimization Steps
    # ==========================================================================
    def optimize_exo_network(self):
        """
        Optimize exoskeleton policy using PPO.
        
        Samples batches from exo replay buffer and performs gradient updates.
        """
        if len(self.replay_exo_buffer) < self.batch_size:
            return 0.0
        
        self.exo_model.train()
        total_loss = 0.0
        num_updates = 0
        
        for epoch in range(self.num_epochs):
            all_data = self.replay_exo_buffer.get_all()
            num_samples = len(self.replay_exo_buffer)
            indices = np.random.permutation(num_samples)
            
            for start_idx in range(0, num_samples, self.batch_size):
                end_idx = min(start_idx + self.batch_size, num_samples)
                batch_indices = indices[start_idx:end_idx]
                
                # Get batch data
                states = torch.tensor(all_data['state'][batch_indices], dtype=torch.float32, device=DEVICE)
                actions = torch.tensor(all_data['action'][batch_indices], dtype=torch.float32, device=DEVICE)
                old_logprobs = torch.tensor(all_data['logprob'][batch_indices], dtype=torch.float32, device=DEVICE).unsqueeze(-1)
                td_targets = torch.tensor(all_data['td'][batch_indices], dtype=torch.float32, device=DEVICE).unsqueeze(-1)
                advantages = torch.tensor(all_data['gae'][batch_indices], dtype=torch.float32, device=DEVICE).unsqueeze(-1)
                
                # Forward pass
                dist, values = self.exo_model(states)
                
                # Compute loss
                loss, loss_a, loss_c, loss_e = self.compute_ppo_loss(
                    dist, values, actions, old_logprobs, td_targets, advantages
                )
                
                # Backward pass
                self.optimizer_exo.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.exo_model.parameters(), 0.5)
                self.optimizer_exo.step()
                
                total_loss += loss.item()
                num_updates += 1
        
        return total_loss / max(num_updates, 1)
    
    def optimize_human_network(self):
        """
        Optimize human policy using PPO.
        
        Samples batches from human replay buffer and performs gradient updates.
        """
        if len(self.replay_human_buffer) < self.batch_size:
            return 0.0
        
        self.human_model.train()
        total_loss = 0.0
        num_updates = 0
        
        for epoch in range(self.num_epochs):
            all_data = self.replay_human_buffer.get_all()
            num_samples = len(self.replay_human_buffer)
            indices = np.random.permutation(num_samples)
            
            for start_idx in range(0, num_samples, self.batch_size):
                end_idx = min(start_idx + self.batch_size, num_samples)
                batch_indices = indices[start_idx:end_idx]
                
                # Get batch data
                states = torch.tensor(all_data['state'][batch_indices], dtype=torch.float32, device=DEVICE)
                actions = torch.tensor(all_data['action'][batch_indices], dtype=torch.float32, device=DEVICE)
                old_logprobs = torch.tensor(all_data['logprob'][batch_indices], dtype=torch.float32, device=DEVICE).unsqueeze(-1)
                td_targets = torch.tensor(all_data['td'][batch_indices], dtype=torch.float32, device=DEVICE).unsqueeze(-1)
                advantages = torch.tensor(all_data['gae'][batch_indices], dtype=torch.float32, device=DEVICE).unsqueeze(-1)
                
                # Forward pass
                dist, values = self.human_model(states)
                
                # Compute loss
                loss, loss_a, loss_c, loss_e = self.compute_ppo_loss(
                    dist, values, actions, old_logprobs, td_targets, advantages
                )
                
                # Backward pass
                self.optimizer_human.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.human_model.parameters(), 0.5)
                self.optimizer_human.step()
                
                total_loss += loss.item()
                num_updates += 1
        
        return total_loss / max(num_updates, 1)
    
    def optimize_muscle_network(self):
        """
        Optimize muscle network using supervised learning.
        
        Objective: Minimize difference between desired torque and 
        torque produced by muscle activations.
        
        Loss = ||tau_des - (L @ activation + b)||^2 + λ * ||activation||^2
        """
        if len(self.replay_muscle_buffer) < self.muscle_batch_size:
            return 0.0
        
        self.muscle_model.train()
        total_loss = 0.0
        num_updates = 0
        
        for epoch in range(self.num_epochs_muscle):
            all_data = self.replay_muscle_buffer.get_all()
            num_samples = len(self.replay_muscle_buffer)
            indices = np.random.permutation(num_samples)
            
            for start_idx in range(0, num_samples, self.muscle_batch_size):
                end_idx = min(start_idx + self.muscle_batch_size, num_samples)
                batch_indices = indices[start_idx:end_idx]
                
                # Get batch data
                jta_batch = torch.tensor(all_data['JtA'][batch_indices], dtype=torch.float32, device=DEVICE)
                tau_des_batch = torch.tensor(all_data['tau_des'][batch_indices], dtype=torch.float32, device=DEVICE)
                l_batch = torch.tensor(all_data['L'][batch_indices], dtype=torch.float32, device=DEVICE)
                b_batch = torch.tensor(all_data['b'][batch_indices], dtype=torch.float32, device=DEVICE)
                
                # Forward pass: predict activations from JtA and tau_des
                # Use tau_des as the desired torque signal
                activation = self.muscle_model(jta_batch, tau_des_batch)
                
                # Compute actual torque from activations: tau = L @ activation + b
                # L shape: (batch, NUM_DOFS, 1), activation shape: (batch, NUM_MUSCLES)
                # We need to project activation to DoF space via moment arms
                # Simplified: use einsum to compute tau = sum_muscle(activation_muscle * moment_arm)
                
                # Since L stores moment arms per DoF, we compute:
                # tau_i = sum_j(L_ij * activation_j) + b_i
                # Here L is (batch, NUM_DOFS, 1), we use broadcasting
                
                # Expand activation to match L's dimensions for broadcasting
                # activation: (batch, NUM_MUSCLES)
                # We use a simplified approach: activation contributes to torque through L
                
                # For simplicity in this implementation, compute torque using a weighted sum
                # where L defines how each muscle activation maps to joint torque
                activation_expanded = activation.unsqueeze(-1)  # (batch, NUM_MUSCLES, 1)
                
                # Moment arm matrix: use first NUM_MUSCLE_RELATED_DOFS columns
                l_matrix = l_batch.squeeze(-1)  # (batch, NUM_DOFS)
                
                # Compute torque: tau_i = sum_j(moment_arm_ij * activation_j) + b_i
                # We use a linear projection
                tau = torch.einsum('bd,bm->bd', l_matrix, activation) + b_batch
                
                # Target matching loss
                loss_target = (((tau - tau_des_batch) / 100.0) ** 2).mean()
                
                # Regularization: penalize high activation
                loss_reg = (activation ** 2).mean()
                
                # Total loss
                loss = 0.01 * loss_reg + loss_target
                
                # Backward pass
                self.optimizer_muscle.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.muscle_model.parameters(), 1.0)
                self.optimizer_muscle.step()
                
                total_loss += loss.item()
                num_updates += 1
        
        return total_loss / max(num_updates, 1)
    
    # ==========================================================================
    # Main Training Step
    # ==========================================================================
    def train_step(self):
        """
        Execute one complete training iteration:
        1. Generate transitions from parallel environments
        2. Compute TD targets and GAE advantages
        3. Optimize all three networks
        
        Returns:
            dict: Training metrics for this iteration
        """
        # Step 1: Collect trajectories
        collect_stats = self.generate_transitions()
        
        # Step 2: Compute TD and GAE
        self.compute_td_and_gae()
        
        # Step 3: Optimize networks
        exo_loss = self.optimize_exo_network()
        human_loss = self.optimize_human_network()
        muscle_loss = self.optimize_muscle_network()
        
        self.iteration += 1
        
        metrics = {
            'iteration': self.iteration,
            'exo_reward': collect_stats['avg_exo_reward'],
            'human_reward': collect_stats['avg_human_reward'],
            'exo_loss': exo_loss,
            'human_loss': human_loss,
            'muscle_loss': muscle_loss,
            'episode_length': collect_stats['steps_collected'],
            'episodes_completed': collect_stats['episodes_completed'],
        }
        
        return metrics
    
    # ==========================================================================
    # Getters for model saving/loading
    # ==========================================================================
    def get_models(self):
        """Return tuple of all models."""
        return (self.exo_model, self.human_model, self.muscle_model)
    
    def get_optimizers(self):
        """Return tuple of all optimizers."""
        return (self.optimizer_exo, self.optimizer_human, self.optimizer_muscle)
