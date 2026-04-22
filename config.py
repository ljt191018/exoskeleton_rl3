"""
Configuration file for Human-Exoskeleton Co-Simulation RL Training.
Defines all hyperparameters, network architectures, and environment dimensions.
"""

import numpy as np
import torch

# ==============================================================================
# Environment Selection
# ==============================================================================
# Set to 'myosuite' to use MyoSuite, 'custom' to use built-in 2D simulator
ENV_BACKEND = 'custom'          # 'custom' or 'myosuite'

# MyoSuite environment name (used when ENV_BACKEND == 'myosuite')
MYOSUITE_ENV_NAME = 'myoLegWalk-v0'
# Other options:
#   Locomotion: 'myoLegWalk-v0', 'myoChallengeOslRunFixed-v0', 'myoChallengeOslRunRandom-v0'
#   Upper limb: 'myoElbowPose1D6MRandom-v0'
#   Hand: 'myoHandPoseRandom-v0', 'myoHandKeyTurnFixed-v0'

# Exoskeleton assistance ratio (0 = no assistance, 1 = full compensation)
MYOSUITE_EXO_RATIO = 0.3

# ==============================================================================
# Training Hyperparameters
# ==============================================================================
MAX_ITERATION = 100000          # Total training iterations
REPLAY_BUFFER_SIZE = 30000      # Max transitions per buffer
NUM_AGENT = 16                  # Number of parallel simulation environments
BATCH_SIZE = 128                # Mini-batch size for PPO
MUSCLE_BATCH_SIZE = 256         # Mini-batch size for muscle network
NUM_EPOCHS = 10                 # PPO update epochs per iteration
NUM_EPOCHS_MUSCLE = 10          # Muscle network update epochs
LEARNING_RATE = 1e-4            # Adam learning rate
GAMMA = 0.99                    # Discount factor for TD
LAMBDA = 0.99                   # GAE lambda parameter
WEIGHT_ENTROPY = 0.001          # Entropy bonus coefficient (positive for exploration)
CLIP_EPSILON = 0.2              # PPO clip ratio
MAX_EPISODE_LENGTH = 1000       # Max steps per episode

# ==============================================================================
# Human Body Dimensions (2D Bipedal Model)
# ==============================================================================
# Body segments: [torso, left_thigh, left_shank, left_foot, right_thigh, right_shank, right_foot]
NUM_BODY_SEGMENTS = 7

# Degrees of freedom (DoFs) per joint:
# pelvis_tx, pelvis_ty, pelvis_rot, 
# left_hip, left_knee, left_ankle,
# right_hip, right_knee, right_ankle
NUM_DOFS = 9                    # Total joint DoFs
NUM_MUSCLES = 18                # Total muscles (bi-articular muscles included)

# Muscle-related DoFs: muscles act on the same DoFs as joint torques
NUM_MUSCLE_RELATED_DOFS = 9    # Same as NUM_DOFS for this implementation

# ==============================================================================
# Observation/Action Dimensions
# ==============================================================================
# Human state: [joint_angles(9), joint_velocities(9), com_pos(2), com_vel(2), 
#               foot_contacts(2), target_velocity(1), phase(1)] ≈ 26
NUM_HUMAN_STATES = 26
NUM_HUMAN_ACTIONS = 9           # Desired joint torques for each DoF

# Exoskeleton state: [joint_angles(9), joint_velocities(9), interaction_forces(6),
#                    battery_level(1), assistance_mode(1), human_intent(3)] ≈ 29
NUM_EXO_STATES = 29
NUM_EXO_ACTIONS = 9             # Assistance torques for each DoF

# ==============================================================================
# Network Architecture Config
# ==============================================================================
# MuscleNN
MUSCLE_NUM_H1 = 1024
MUSCLE_NUM_H2 = 512
MUSCLE_NUM_H3 = 512

# ExoNN
EXO_NUM_H1 = 128
EXO_NUM_H2 = 64

# HumanNN
HUMAN_NUM_H1 = 256
HUMAN_NUM_H2 = 256

# ==============================================================================
# Simulation Physics Parameters
# ==============================================================================
SIM_DT = 0.001                  # Simulation time step (1ms)
CONTROL_DT = 0.01               # Control frequency (100Hz)
GRAVITY = np.array([0, -9.81])  # 2D gravity vector

# Segment masses (kg) and lengths (m)
SEGMENT_MASS = np.array([35.0, 8.0, 4.0, 1.0, 8.0, 4.0, 1.0])
SEGMENT_LENGTH = np.array([0.5, 0.45, 0.5, 0.2, 0.45, 0.5, 0.2])

# Joint limits (rad)
JOINT_LIMITS = {
    'hip': (-0.5, 0.8),
    'knee': (-0.1, 2.0),
    'ankle': (-0.5, 0.5),
}

# Muscle parameters
MUSCLE_MAX_FORCE = 5000.0       # Maximum isometric force (N)
TENDON_SLACK_LENGTH = 0.2       # Tendon slack length (m)
OPTIMAL_FIBER_LENGTH = 0.1      # Optimal fiber length (m)

# ==============================================================================
# Reward Function Weights
# ==============================================================================
REWARD_TRACKING_WEIGHT = 1.0    # Target velocity tracking
REWARD_STABILITY_WEIGHT = 0.5   # Postural stability
REWARD_EFFORT_WEIGHT = 0.001    # Energy minimization
REWARD_SURVIVAL_WEIGHT = 1.0    # Per-step survival bonus

# ==============================================================================
# Device Configuration
# ==============================================================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==============================================================================
# Logging & Checkpointing
# ==============================================================================
LOG_INTERVAL = 10               # Log every N iterations
SAVE_INTERVAL = 100             # Save model every N iterations
CHECKPOINT_DIR = './checkpoints'
LOG_DIR = './logs'
