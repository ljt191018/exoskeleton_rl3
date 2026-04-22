"""
Main entry point for Human-Exoskeleton Co-Simulation Training.

Runs the PPO training loop with three parallel learning processes:
1. Exoskeleton policy learning
2. Human movement policy learning
3. Muscle activation supervised learning

Usage:
    python main.py [--config CONFIG_PATH] [--checkpoint CHECKPOINT_PATH]

Features:
- Automatic checkpoint saving/loading
- Comprehensive training logs
- Graceful interruption handling
- Progress tracking
"""

import os
import sys
import time
import argparse
import signal

import numpy as np
import torch

from config import (
    MAX_ITERATION, LOG_INTERVAL, SAVE_INTERVAL,
    CHECKPOINT_DIR, LOG_DIR, DEVICE, NUM_AGENT,
    ENV_BACKEND, MYOSUITE_ENV_NAME, MYOSUITE_EXO_RATIO
)
from training import PPOTrainer
from utils import (
    save_checkpoint, load_checkpoint,
    TrainingLogger, set_seed, count_parameters, format_time
)


# ==============================================================================
# Argument Parser
# ==============================================================================
def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train Human-Exoskeleton Co-Simulation with PPO'
    )
    parser.add_argument(
        '--seed', type=int, default=42,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--max-iterations', type=int, default=MAX_ITERATION,
        help='Maximum number of training iterations'
    )
    parser.add_argument(
        '--checkpoint', type=str, default=None,
        help='Path to checkpoint to resume from'
    )
    parser.add_argument(
        '--num-agents', type=int, default=NUM_AGENT,
        help='Number of parallel environments'
    )
    parser.add_argument(
        '--lr', type=float, default=1e-4,
        help='Learning rate'
    )
    parser.add_argument(
        '--no-save', action='store_true',
        help='Disable checkpoint saving'
    )
    parser.add_argument(
        '--log-interval', type=int, default=LOG_INTERVAL,
        help='Log interval (iterations)'
    )
    parser.add_argument(
        '--save-interval', type=int, default=SAVE_INTERVAL,
        help='Checkpoint save interval (iterations)'
    )
    # === MyoSuite options ===
    parser.add_argument(
        '--backend', type=str, default=ENV_BACKEND,
        choices=['custom', 'myosuite'],
        help='Environment backend: custom (2D sim) or myosuite (MuJoCo)'
    )
    parser.add_argument(
        '--env-name', type=str, default=MYOSUITE_ENV_NAME,
        help='MyoSuite environment name (e.g., myoLegWalk-v0, myoChallengeOslRunFixed-v0)'
    )
    parser.add_argument(
        '--exo-ratio', type=float, default=MYOSUITE_EXO_RATIO,
        help='Exoskeleton assistance ratio (0=none, 1=full compensation)'
    )
    parser.add_argument(
        '--target-speed', type=float, default=1.25,
        help='Target walking speed for locomotion tasks'
    )
    return parser.parse_args()


# ==============================================================================
# Graceful Shutdown Handler
# ==============================================================================
class GracefulKiller:
    """Handles graceful shutdown on SIGINT/SIGTERM."""
    
    def __init__(self):
        self.kill_now = False
        signal.signal(signal.SIGINT, self.exit_gracefully)
        signal.signal(signal.SIGTERM, self.exit_gracefully)
    
    def exit_gracefully(self, signum, frame):
        print("\nReceived shutdown signal. Saving checkpoint...")
        self.kill_now = True


# ==============================================================================
# Training Loop
# ==============================================================================
def train(args):
    """
    Main training loop.
    
    Args:
        args: Parsed command line arguments
    """
    # Set random seed
    set_seed(args.seed)
    
    # Setup directories
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # Initialize logger
    logger = TrainingLogger(LOG_DIR)
    killer = GracefulKiller()
    
    # Print training configuration
    print("\n" + "="*70)
    print("  Human-Exoskeleton Co-Simulation Training")
    print("  Algorithm: PPO with Three Parallel Learning Processes")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Backend:            {args.backend}")
    if args.backend == 'myosuite':
        print(f"  Env Name:           {args.env_name}")
        print(f"  Exo Ratio:          {args.exo_ratio}")
        print(f"  Target Speed:       {args.target_speed}")
    print(f"  Device:             {DEVICE}")
    print(f"  Parallel Agents:    {args.num_agents}")
    print(f"  Max Iterations:     {args.max_iterations}")
    print(f"  Learning Rate:      {args.lr}")
    print(f"  Random Seed:        {args.seed}")
    print(f"  Log Interval:       {args.log_interval}")
    print(f"  Save Interval:      {args.save_interval}")
    print(f"  Checkpoint Dir:     {CHECKPOINT_DIR}")
    print(f"  Log Dir:            {LOG_DIR}")
    
    # Override config backend for this run
    import config as config_module
    config_module.ENV_BACKEND = args.backend
    
    # Initialize trainer
    print("\nInitializing trainer...")
    trainer = PPOTrainer(num_agents=args.num_agents, learning_rate=args.lr)
    
    # Print model parameters
    exo_model, human_model, muscle_model = trainer.get_models()
    print(f"\nModel Parameters:")
    print(f"  Exoskeleton Net:    {count_parameters(exo_model):,} params")
    print(f"  Human Net:          {count_parameters(human_model):,} params")
    print(f"  Muscle Net:         {count_parameters(muscle_model):,} params")
    print(f"  Total:              {count_parameters(exo_model) + count_parameters(human_model) + count_parameters(muscle_model):,} params")
    
    # Load checkpoint if specified
    start_iteration = 0
    if args.checkpoint and os.path.exists(args.checkpoint):
        start_iteration = load_checkpoint(
            trainer.get_models(),
            trainer.get_optimizers(),
            args.checkpoint
        )
        trainer.iteration = start_iteration
    
    # Training loop
    print(f"\nStarting training from iteration {start_iteration}...")
    print("="*70 + "\n")
    
    start_time = time.time()
    best_exo_reward = -float('inf')
    
    for iteration in range(start_iteration, args.max_iterations):
        # Check for shutdown signal
        if killer.kill_now:
            break
        
        # Run training step
        iter_start = time.time()
        metrics = trainer.train_step()
        iter_time = time.time() - iter_start
        
        # Update best reward
        if metrics['exo_reward'] > best_exo_reward:
            best_exo_reward = metrics['exo_reward']
        
        # Logging
        if (iteration + 1) % args.log_interval == 0 or iteration == 0:
            elapsed = time.time() - start_time
            avg_iter_time = elapsed / (iteration + 1 - start_iteration)
            remaining_iters = args.max_iterations - iteration - 1
            eta = avg_iter_time * remaining_iters
            
            log_metrics = {
                'iteration': iteration + 1,
                'exo_reward': metrics['exo_reward'],
                'human_reward': metrics['human_reward'],
                'exo_loss': metrics['exo_loss'],
                'human_loss': metrics['human_loss'],
                'muscle_loss': metrics['muscle_loss'],
                'episode_length': metrics['episode_length'],
                'iter_time': iter_time,
                'elapsed': format_time(elapsed),
                'eta': format_time(eta),
                'best_exo_reward': best_exo_reward,
            }
            
            logger.log(iteration + 1, log_metrics)
            
            # Print progress
            print(f"[{iteration+1:5d}/{args.max_iterations}] "
                  f"ExoR={metrics['exo_reward']:7.3f} "
                  f"HumR={metrics['human_reward']:7.3f} | "
                  f"Loss: Exo={metrics['exo_loss']:7.4f} "
                  f"Hum={metrics['human_loss']:7.4f} "
                  f"Mus={metrics['muscle_loss']:7.4f} | "
                  f"Steps={metrics['episode_length']:4d} | "
                  f"Time={iter_time:.2f}s ETA={format_time(eta)}")
        
        # Save checkpoint
        if not args.no_save and (iteration + 1) % args.save_interval == 0:
            save_checkpoint(
                trainer.get_models(),
                trainer.get_optimizers(),
                iteration + 1
            )
    
    # Final save
    if not args.no_save:
        save_checkpoint(
            trainer.get_models(),
            trainer.get_optimizers(),
            trainer.iteration
        )
    
    # Training complete
    total_time = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"Training complete!")
    print(f"  Total iterations:   {trainer.iteration}")
    print(f"  Total time:         {format_time(total_time)}")
    print(f"  Best exo reward:    {best_exo_reward:.4f}")
    print(f"  Final checkpoint:   {CHECKPOINT_DIR}")
    print(f"{'='*70}\n")
    
    return trainer


# ==============================================================================
# Evaluation Mode
# ==============================================================================
def evaluate(checkpoint_path, num_episodes=5, render=False):
    """
    Evaluate trained models.
    
    Args:
        checkpoint_path: Path to checkpoint file
        num_episodes: Number of evaluation episodes
        render: Whether to print detailed state info
    """
    print(f"\nLoading checkpoint: {checkpoint_path}")
    
    trainer = PPOTrainer(num_agents=1)
    load_checkpoint(trainer.get_models(), trainer.get_optimizers(), checkpoint_path)
    
    exo_model, human_model, muscle_model = trainer.get_models()
    env = trainer.env.envs[0]
    
    print(f"\nRunning {num_episodes} evaluation episodes...")
    
    for ep in range(num_episodes):
        obs = env.reset()
        ep_exo_reward = 0.0
        ep_human_reward = 0.0
        steps = 0
        
        while not env.is_end_of_episode() and steps < MAX_EPISODE_LENGTH:
            # Get deterministic actions
            exo_action = exo_model.get_action(obs['exo'], deterministic=True)
            human_action = human_model.get_action(obs['human'], deterministic=True)
            
            # Set actions
            env.set_exo_actions(exo_action)
            env.set_human_actions(human_action)
            
            # Muscle activation
            muscle_torque = env.get_muscle_torques()
            desired_torque = env.get_desired_torques_human()
            
            muscle_torque_t = torch.tensor(muscle_torque[:NUM_MUSCLE_RELATED_DOFS], 
                                            dtype=torch.float32, device=DEVICE).reshape(1, -1)
            desired_torque_t = torch.tensor(desired_torque, 
                                             dtype=torch.float32, device=DEVICE).reshape(1, -1)
            
            with torch.no_grad():
                activation = muscle_model(muscle_torque_t, desired_torque_t)
            
            env.set_activation_levels(activation.cpu().numpy().flatten())
            
            # Step
            result = env.steps()
            ep_exo_reward += result['exo_reward']
            ep_human_reward += result['human_reward']
            steps += 1
            
            obs = env.get_observations()
        
        print(f"Episode {ep+1}: Steps={steps}, ExoReward={ep_exo_reward:.2f}, HumanReward={ep_human_reward:.2f}")


# ==============================================================================
# Main Entry Point
# ==============================================================================
if __name__ == "__main__":
    args = parse_args()
    
    # Check if evaluating
    if args.checkpoint and not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    
    # Run training
    try:
        trainer = train(args)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
