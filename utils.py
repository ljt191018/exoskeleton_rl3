"""
Utility functions for PPO training.
Includes GAE computation, logging, and model checkpointing.
"""

import os
import time
import numpy as np
import torch
from config import GAMMA, LAMBDA, CHECKPOINT_DIR, LOG_DIR


# ==============================================================================
# Generalized Advantage Estimation (GAE)
# ==============================================================================
def compute_gae(rewards, values, dones, gamma=GAMMA, lam=LAMBDA):
    """
    Compute Generalized Advantage Estimation (GAE) and TD targets.
    
    Based on "High-Dimensional Continuous Control Using Generalized Advantage Estimation"
    (Schulman et al., 2016).
    
    Args:
        rewards: np.ndarray of shape (T,) - step rewards
        values: np.ndarray of shape (T,) - value function estimates
        dones: np.ndarray of shape (T,) - episode termination flags (1 if done)
        gamma: Discount factor
        lam: GAE lambda parameter
        
    Returns:
        tuple: (advantages, td_targets)
            advantages: np.ndarray of shape (T,)
            td_targets: np.ndarray of shape (T,)
    """
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    td_targets = np.zeros(T, dtype=np.float32)
    
    # Compute TD errors: delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
    deltas = np.zeros(T, dtype=np.float32)
    for t in range(T):
        if t < T - 1 and not dones[t]:
            deltas[t] = rewards[t] + gamma * values[t + 1] - values[t]
        else:
            deltas[t] = rewards[t] - values[t]
    
    # Compute GAE recursively: A_t = delta_t + gamma * lambda * A_{t+1}
    gae = 0.0
    for t in reversed(range(T)):
        if dones[t]:
            gae = 0.0
        gae = deltas[t] + gamma * lam * gae
        advantages[t] = gae
        td_targets[t] = advantages[t] + values[t]
    
    return advantages, td_targets


def compute_td_and_gae_vectorized(rewards, values, gamma=GAMMA, lam=LAMBDA):
    """
    Vectorized GAE computation for a single continuous episode (no terminations).
    
    Args:
        rewards: np.ndarray of shape (T,)
        values: np.ndarray of shape (T,)
        gamma: Discount factor
        lam: GAE lambda parameter
        
    Returns:
        tuple: (advantages, td_targets)
    """
    T = len(rewards)
    
    # Extend values with bootstrap for the last step
    values_ext = np.append(values, values[-1])
    
    # TD errors
    deltas = rewards + gamma * values_ext[1:] - values_ext[:T]
    
    # GAE as exponentially-weighted average of TD errors
    advantages = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        gae = deltas[t] + gamma * lam * gae
        advantages[t] = gae
    
    td_targets = advantages + values
    
    return advantages, td_targets


# ==============================================================================
# Logger
# ==============================================================================
class TrainingLogger:
    """Simple logger for training metrics."""
    
    def __init__(self, log_dir=LOG_DIR):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        self.log_file = os.path.join(log_dir, f'training_{time.strftime("%Y%m%d_%H%M%S")}.log')
        self.metrics = {
            'iteration': [],
            'exo_reward': [],
            'human_reward': [],
            'muscle_loss': [],
            'exo_loss': [],
            'human_loss': [],
            'episode_length': [],
        }
        
        # Write header
        with open(self.log_file, 'w') as f:
            f.write("iteration,exo_reward,human_reward,muscle_loss,exo_loss,human_loss,episode_length\n")
    
    def log(self, iteration, metrics_dict):
        """
        Log metrics for an iteration.
        
        Args:
            iteration: Training iteration number
            metrics_dict: dict with keys matching self.metrics
        """
        self.metrics['iteration'].append(iteration)
        
        for key, value in metrics_dict.items():
            if key in self.metrics:
                self.metrics[key].append(value)
        
        # Write to CSV
        line = f"{iteration}"
        for key in ['exo_reward', 'human_reward', 'muscle_loss', 'exo_loss', 'human_loss', 'episode_length']:
            val = metrics_dict.get(key, 0.0)
            line += f",{val:.6f}"
        line += "\n"
        
        with open(self.log_file, 'a') as f:
            f.write(line)
    
    def print_summary(self, iteration, metrics_dict):
        """Print a summary of recent training progress."""
        print(f"\n{'='*60}")
        print(f"Iteration {iteration}")
        print(f"{'-'*60}")
        for key, value in metrics_dict.items():
            if isinstance(value, float):
                print(f"  {key:20s}: {value:10.4f}")
            else:
                print(f"  {key:20s}: {value}")
        print(f"{'='*60}\n")


# ==============================================================================
# Model Checkpointing
# ==============================================================================
def save_checkpoint(models, optimizers, iteration, checkpoint_dir=CHECKPOINT_DIR):
    """
    Save model and optimizer states.
    
    Args:
        models: tuple of (exo_model, human_model, muscle_model)
        optimizers: tuple of (exo_opt, human_opt, muscle_opt)
        iteration: Current training iteration
        checkpoint_dir: Directory to save checkpoints
    """
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    exo_model, human_model, muscle_model = models
    exo_opt, human_opt, muscle_opt = optimizers
    
    checkpoint = {
        'iteration': iteration,
        'exo_model_state': exo_model.state_dict(),
        'human_model_state': human_model.state_dict(),
        'muscle_model_state': muscle_model.state_dict(),
        'exo_optimizer_state': exo_opt.state_dict(),
        'human_optimizer_state': human_opt.state_dict(),
        'muscle_optimizer_state': muscle_opt.state_dict(),
    }
    
    path = os.path.join(checkpoint_dir, f'checkpoint_iter_{iteration}.pt')
    torch.save(checkpoint, path)
    print(f"Checkpoint saved: {path}")


def load_checkpoint(models, optimizers, checkpoint_path):
    """
    Load model and optimizer states from checkpoint.

    Args:
        models: tuple of (exo_model, human_model, muscle_model)
        optimizers: tuple of (exo_opt, human_opt, muscle_opt) or None
        checkpoint_path: Path to checkpoint file

    Returns:
        int: Iteration number from checkpoint
    """
    # 使用 weights_only=False 避免警告，同时保证兼容性（检查点文件是可信的）
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    exo_model, human_model, muscle_model = models
    exo_model.load_state_dict(checkpoint['exo_model_state'])
    human_model.load_state_dict(checkpoint['human_model_state'])
    muscle_model.load_state_dict(checkpoint['muscle_model_state'])

    # 仅当优化器参数不为 None 时才加载优化器状态
    if optimizers is not None:
        exo_opt, human_opt, muscle_opt = optimizers
        exo_opt.load_state_dict(checkpoint['exo_optimizer_state'])
        human_opt.load_state_dict(checkpoint['human_optimizer_state'])
        muscle_opt.load_state_dict(checkpoint['muscle_optimizer_state'])

    print(f"Checkpoint loaded: {checkpoint_path}")
    return checkpoint['iteration']


# ==============================================================================
# Helper Functions
# ==============================================================================
def set_seed(seed):
    """Set random seed for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_time(seconds):
    """Format seconds into human-readable time string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"
