# MyoSuite Integration Guide

This document describes how to connect the Human-Exoskeleton RL training system to **MyoSuite** -- a collection of physiologically realistic musculoskeletal environments based on the MuJoCo physics engine.

## Table of Contents

1. [Overview](#overview)
2. [What Changed](#what-changed)
3. [Installation](#installation)
4. [Usage](#usage)
5. [Architecture Comparison](#architecture-comparison)
6. [How Exoskeleton Force is Applied](#how-exoskeleton-force-is-applied)
7. [Observation Construction](#observation-construction)
8. [Supported Environments](#supported-environments)
9. [Troubleshooting](#troubleshooting)

---

## Overview

### Before (Custom 2D Simulator)

```
HumanNN -> desired torques -> MuscleNN -> activations -> Custom Physics (Python)
ExoNN   -> assist torques  -----------------------------^                    (simplified 2D)
```

### After (MyoSuite + MuJoCo)

```
HumanNN -> desired torques -> MuscleNN -> activations -> MyoSuite env.step()
ExoNN   -> assist torques  -> qfrc_applied --------------^                    (full MuJoCo 3D)
```

**Key difference**: MyoSuite handles all physics simulation internally using MuJoCo. Our code only needs to:
1. Extract observations from `info['obs_dict']`
2. Send muscle activations to `env.step(action)`
3. Apply exoskeleton forces via `data.qfrc_applied`

---

## What Changed

### New File

| File | Purpose |
|------|---------|
| `myosuite_env.py` | MyoSuite environment wrapper -- replaces `environment.py` for MyoSuite backend |

### Modified Files

| File | Change |
|------|--------|
| `config.py` | Added `ENV_BACKEND`, `MYOSUITE_ENV_NAME`, `MYOSUITE_EXO_RATIO` |
| `env_manager.py` | Auto-detects backend; creates MyoSuite or custom envs accordingly |
| `training.py` | Reads dimensions dynamically from environment instead of hardcoded values |
| `main.py` | Added `--backend`, `--env-name`, `--exo-ratio` CLI arguments |

### Unchanged Files

| File | Why unchanged |
|------|--------------|
| `models.py` | Network architectures are generic; dimensions passed at construction |
| `buffers.py` | Replay buffer logic is independent of environment backend |
| `utils.py` | GAE, logging, checkpointing work the same way |

---

## Installation

### 1. Install MyoSuite

```bash
pip install myosuite
```

For detailed installation instructions:
https://github.com/MyoHub/myosuite

### 2. Verify Installation

```bash
python -m myosuite.tests.test_myo
```

### 3. List Available Environments

```python
from myosuite.utils import gym
import myosuite

# Print all registered environments
for env_id in sorted(gym.envs.registry.keys()):
    if 'myo' in env_id.lower():
        print(env_id)
```

---

## Usage

### Command Line

**Use MyoSuite backend:**
```bash
python main.py \
    --backend myosuite \
    --env-name myoLegWalk-v0 \
    --num-agents 16 \
    --max-iterations 100000 \
    --exo-ratio 0.3 \
    --target-speed 1.25
```

**Use original custom 2D simulator (default):**
```bash
python main.py \
    --backend custom \
    --num-agents 16 \
    --max-iterations 100000
```

### Programmatic

```python
from config import ENV_BACKEND, MYOSUITE_ENV_NAME

# Set backend
ENV_BACKEND = 'myosuite'
MYOSUITE_ENV_NAME = 'myoChallengeOslRunRandom-v0'
MYOSUITE_EXO_RATIO = 0.4

from training import PPOTrainer

trainer = PPOTrainer(num_agents=16, learning_rate=1e-4)
# EnvManager automatically creates MyoSuite environments
```

### Quick Test

```python
from myosuite_env import MyoSuiteEnv

# Create environment
env = MyoSuiteEnv('myoLegWalk-v0', seed=42)

# Reset
obs = env.reset()
print(f"Human obs shape: {obs['human'].shape}")   # e.g., (260,)
print(f"Exo obs shape:   {obs['exo'].shape}")     # e.g., (261,)

# Take random actions
import numpy as np

for _ in range(100):
    # Get observations
    states_human = obs['human']
    states_exo = obs['exo']
    
    # Random actions
    human_action = np.random.randn(env.num_human_actions)
    exo_action = np.random.randn(env.num_exo_actions)
    
    # Set actions
    env.set_human_actions(human_action)
    env.set_exo_actions(exo_action)
    
    # Random muscle activations
    activations = np.random.uniform(0, 1, size=env.num_muscles)
    env.set_activation_levels(activations)
    
    # Step
    result = env.steps()
    print(f"Step {_}: human_reward={result['human_reward']:.3f}, "
          f"exo_reward={result['exo_reward']:.3f}, done={result['done']}")
    
    if result['done']:
        obs = env.reset()
    else:
        obs = env.get_observations()
```

---

## Architecture Comparison

### Data Flow: Custom vs MyoSuite

```
Custom Backend (environment.py):
================================
1. HumanNN outputs 9D torque
2. ExoNN outputs 9D torque
3. MuscleNN converts to 18D activation
4. Custom Python physics integrates:
   - Simplified mass matrix (diagonal)
   - Hand-written Hill-type muscles
   - Spring-damper ground contact
   - Semi-implicit Euler (1ms step)
5. Custom reward computation

MyoSuite Backend (myosuite_env.py):
===================================
1. HumanNN outputs N-D torque (env-dependent)
2. ExoNN outputs N-D torque
3. MuscleNN converts to M-D activation (env-dependent)
4. MyoSuite/MuJoCo handles physics:
   - Full articulated body algorithm
   - Hill-type muscles from OpenSim calibration
   - Complete contact dynamics
   - 1kHz physics / 100Hz control
5. MyoSuite computes task reward
   + custom exo reward
```

### Dimension Differences

| Dimension | Custom 2D | MyoSuite (myoLegWalk) | MyoSuite (myoChallengeOslRun) |
|-----------|-----------|----------------------|------------------------------|
| Muscles | 18 | ~80-160 | 54 |
| DoFs | 9 | ~23 | ~21 |
| Human obs | 26 | ~260+ | ~300+ |
| Exo obs | 29 | ~260+ | ~300+ |
| Human action | 9 (torques) | ~23 (torques) | ~21 (torques) |
| Exo action | 9 (torques) | ~23 (torques) | ~21 (torques) |
| Muscle action | 18 (activations) | ~80-160 (activations) | 54 (activations) |

**Note**: Dimensions are automatically detected at runtime from the MyoSuite environment. No manual configuration needed.

---

## How Exoskeleton Force is Applied

MyoSuite uses MuJoCo's `qfrc_applied` to inject external generalized forces:

```python
def _apply_exo_force(self, exo_torque):
    # Scale by assistance ratio (e.g., 30%)
    scaled_torque = exo_torque * self.exo_assist_ratio * 100.0
    
    # Apply to specific DoFs (e.g., hip, knee, ankle)
    for idx in self.exo_dof_indices:
        self.data.qfrc_applied[idx] += scaled_torque[idx]
```

The exoskeleton configuration per environment is defined in `MyoSuiteEnv.ENV_CONFIGS`:

```python
ENV_CONFIGS = {
    'myoLegWalk-v0': {
        # Exoskeleton assists these joints
        'exo_dof_names': [
            'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r',  # Right leg
            'hip_flexion_l', 'knee_angle_l', 'ankle_angle_l'   # Left leg
        ],
        'exo_assist_ratio': 0.3,  # 30% of biological torque
    },
    'myoChallengeOslRunRandom-v0': {
        # Only biological leg has exoskeleton
        'exo_dof_names': [
            'hip_flexion_r', 'knee_angle_r', 'ankle_angle_r'
        ],
        'exo_assist_ratio': 0.4,
    },
}
```

### Adding Exoskeleton to New Environments

To add exoskeleton support for a new MyoSuite environment:

1. Find the joint names in the MuJoCo model:
```python
env = gym.make('myoNewEnv-v0')
env.reset()
# Print all joint names
for i in range(env.sim.model.njnt):
    print(f"Joint {i}: {env.sim.model.joint_id2name(i)}")
```

2. Add configuration to `ENV_CONFIGS`:
```python
'myoNewEnv-v0': {
    'exo_dof_names': ['joint_name_1', 'joint_name_2'],
    'exo_assist_ratio': 0.35,
}
```

---

## Observation Construction

### Human Observation

```python
def _get_human_observation(self):
    obs = np.zeros(self.num_human_states, dtype=np.float32)
    
    # 1. Base MyoSuite observation (~250-300 dims)
    #    - Joint positions (qpos)
    #    - Joint velocities (qvel)
    #    - Muscle activations (act)
    #    - Muscle lengths
    #    - Muscle velocities
    #    - Muscle forces
    #    - COM position/velocity
    #    - Ground reaction forces
    #    - etc.
    obs[:base_dim] = base_obs
    
    # 2. Task features (added by wrapper)
    obs[base_dim + 0] = target_speed     # Desired walking speed
    obs[base_dim + 1] = gait_phase       # sin(2*pi*step/period)
    obs[base_dim + 2] = com_vel_x        # Forward COM velocity
    obs[base_dim + 3] = com_vel_y        # Lateral COM velocity
    
    return obs
```

### Exoskeleton Observation

```python
def _get_exo_observation(self):
    obs = np.zeros(self.num_exo_states, dtype=np.float32)
    
    # 1. Base observation (same as human)
    obs[:base_dim] = base_obs
    
    # 2. Exoskeleton features
    obs[base_dim + 0] = assistance_mode  # 1.0 = active
    obs[base_dim + 1] = target_speed     # Target speed
    obs[base_dim + 2] = current_vel      # Current forward velocity
    obs[base_dim + 3] = torso_angle      # Torso orientation
    obs[base_dim + 4] = exo_effort       | abs(exo_torque) sum
    
    return obs
```

### Accessing Raw MuJoCo Data

For advanced use cases, you can access the full MuJoCo state:

```python
env = MyoSuiteEnv('myoLegWalk-v0')
env.reset()

# MuJoCo data access
sim = env.base_env.sim
model = sim.model
data = sim.data

# Joint positions
qpos = data.qpos.copy()

# Joint velocities
qvel = data.qvel.copy()

# Muscle forces (if available)
if hasattr(data, 'actuator_force'):
    muscle_forces = data.actuator_force.copy()

# Full observation dict
obs_dict = env.obs_dict
print(obs_dict.keys())  # See all available observations
```

Available `obs_dict` keys vary by environment but typically include:
- `time`, `qpos`, `qvel`, `act` (muscle activations)
- `muscle_length`, `muscle_velocity`, `muscle_force`
- `grf` (ground reaction forces)
- `torso_angle`, `model_root_pos`, `model_root_vel`

---

## Supported Environments

### Pre-configured Environments

| Environment | Task | Muscles | Exo DoFs | Exo Ratio |
|-------------|------|---------|----------|-----------|
| `myoLegWalk-v0` | Bipedal walking | ~80 | 6 (both legs) | 0.3 |
| `myoChallengeOslRunFixed-v0` | Prosthetic running (fixed terrain) | 54 | 3 (bio leg) | 0.4 |
| `myoChallengeOslRunRandom-v0` | Prosthetic running (random terrain) | 54 | 3 (bio leg) | 0.4 |
| `myoElbowPose1D6MRandom-v0` | Elbow reaching | 6 | 1 (elbow) | 0.5 |
| `myoHandPoseRandom-v0` | Hand posing | ~39 | None | 0.0 |

### MyoChallenge 2024/2025 Environments

MyoSuite also provides competition environments:

**Locomotion Track:**
- `myoChallengeOslRunFixed-v0`
- `myoChallengeOslRunRandom-v0`

**Manipulation Track:**
- `myoChallengeBimanual-v0`
- `myoChallengePingpong-v0`

For these environments, the exoskeleton configuration may need adjustment based on the specific task requirements.

---

## Troubleshooting

### ImportError: MyoSuite not installed

```
ImportError: MyoSuite not installed. Please run:
  pip install myosuite
```

**Fix:**
```bash
pip install myosuite
```

### Gym API Compatibility

MyoSuite uses an older Gym API (0.21.0) which may conflict with newer `gymnasium`.

**Fix:** MyoSuite provides its own gym wrapper:
```python
from myosuite.utils import gym  # Use MyoSuite's gym, not openai gym
```

Our `myosuite_env.py` handles both APIs automatically.

### Render Mode Error

If you encounter:
```
render_mode expected 'rgb_array' but received 'None'
```

**Fix:** This is a known issue with shimmy compatibility. See:
https://github.com/Beanpow/DynSyn/blob/master/README.md#troubleshooting

### MuJoCo Version

MyoSuite requires MuJoCo 2.1.0 or later. If you have issues:

```bash
pip install mujoco>=2.1.0
```

### CUDA/GPU Memory

MyoSuite environments can be memory-intensive with many parallel agents.

**Fix:** Reduce `num_agents` or use CPU for environments and GPU only for networks:
```bash
python main.py --backend myosuite --num-agents 4  # Reduce from 16
```

### Slow Simulation

MyoSuite runs full MuJoCo physics at 1kHz, which is slower than our custom 2D simulator.

**Tips:**
- Use fewer parallel agents (4-8 instead of 16)
- Reduce `MAX_EPISODE_LENGTH` for faster iterations
- Consider using `SubprocVecEnv` for true parallelism

---

## Performance Notes

| Metric | Custom 2D | MyoSuite (myoLegWalk) |
|--------|-----------|----------------------|
| Physics fidelity | Simplified | Full MuJoCo |
| Simulation speed | ~1000 steps/sec | ~100-300 steps/sec |
| Muscle model | Custom Python | Calibrated OpenSim |
| Contact handling | 2D spring-damper | Full 3D contact |
| Realism | Low | High |
| Training difficulty | Easy | Harder |

**Recommendation**: Start with the custom 2D environment for algorithm debugging, then switch to MyoSuite for final training and evaluation.
