# Human-Exoskeleton Co-Simulation with PPO

A complete, runnable implementation of closed-loop reinforcement learning for human-exoskeleton coordination, based on PPO with three parallel learning processes.

## Project Overview

This system simulates and trains three interacting neural networks:
1. **Human Network** (`SimulationHumanNN`): Learns human movement control policies
2. **Exoskeleton Network** (`SimulationExoNN`): Learns assistive torque policies
3. **Muscle Network** (`MuscleNN`): Maps desired torques to muscle activations via supervised learning

## Files

| File | Description |
|------|-------------|
| `config.py` | All hyperparameters and dimension definitions |
| `models.py` | Neural network architectures (fixed from pseudocode) |
| `environment.py` | 2D bipedal physics simulation with Hill-type muscles |
| `env_manager.py` | Parallel environment manager for concurrent training |
| `buffers.py` | Replay buffers and episode collectors |
| `training.py` | PPO training engine with GAE (fixed from pseudocode) |
| `utils.py` | GAE computation, logging, checkpointing utilities |
| `main.py` | Training entry point with CLI arguments |

## Usage

### Training

```bash
python main.py --max-iterations 10000 --num-agents 16 --lr 1e-4
```

Options:
- `--seed`: Random seed (default: 42)
- `--max-iterations`: Training iterations (default: 100000)
- `--num-agents`: Parallel environments (default: 16)
- `--lr`: Learning rate (default: 1e-4)
- `--checkpoint`: Resume from checkpoint
- `--no-save`: Disable checkpoint saving

### Resuming from Checkpoint

```bash
python main.py --checkpoint checkpoints/checkpoint_iter_1000.pt
```

## Architecture

```
                    ┌─────────────────────────────────────┐
                    │           Simulation Step            │
                    │                                     │
  ┌──────────┐    ┌┴────────────┐    ┌─────────────────┐ │
  │  Human   │───►│ Set Actions │───►│  Physics Engine  │ │
  │  Policy  │    └─────────────┘    └─────────────────┘ │
  └──────────┘                         │                  │
       ▲                               │                  │
       │                        ┌──────▼──────┐           │
       │                        │   Reward    │           │
  ┌────┴──────┐                 │  Computation│           │
  │  GAE/PPO  │◄────────────────└──────┬──────┘           │
  └───────────┘                        │                  │
                                       ▼                  │
                    ┌─────────────────────────────────────┤
                    │     Parallel Environments (x16)      │
                    └─────────────────────────────────────┘
```

## Pseudocode Bug Fixes

### Original Issues and Fixes

| # | Issue | Location | Fix |
|---|-------|----------|-----|
| 1 | `import torch` missing | `Human_exoskeleton_model.py:7` | Added all required imports |
| 2 | `MultiVariateNormal` assigned before import | `Human_exoskeleton_model.py:7` | Fixed to `torch.distributions.Normal` |
| 3 | `num_h1`, `num_h2`, `num_h3` undefined | `Human_exoskeleton_model.py:16-22` | Defined in `config.py` with proper values |
| 4 | `nn.ReLU()` called as function | `Human_exoskeleton_model.py:38` | Changed to `nn.ReLU()(out)` |
| 5 | `EnvManager` not imported | `Closed_loop_training.py:41` | Implemented in `env_manager.py` |
| 6 | `EpisodeBuffer` not defined | `Closed_loop_training.py:60-62` | Implemented in `buffers.py` |
| 7 | `ReplayBuffer` not defined | `Closed_loop_training.py:47-50` | Implemented in `buffers.py` with `push()` API |
| 8 | `self.num_state` etc. undefined | `Closed_loop_training.py:43-45` | Defined in `config.py` as `NUM_*` constants |
| 9 | Variable `i` undefined in loop | `Closed_loop_training.py:83` | Fixed loop indexing in `compute_td_and_gae()` |
| 10 | `stack_tau_des` undefined | `Closed_loop_training.py:188` | Corrected to `tau_des_batch` in tensor operations |
| 11 | Method name mismatch | `Closed_loop_training.py:200` | `OptimizeSimulationNN` → `OptimizeSimulationExoNN` |
| 12 | PPO clip missing | `Closed_loop_training.py:146` | Added `torch.clamp(ratio, 1-ε, 1+ε)` |
| 13 | Variable name errors | `Closed_loop_training.py:129` | Fixed `states[j]` → `states_exo[j]` etc. |
| 14 | `TRAJECTORY_FIELDS` undefined | `Closed_loop_training.py:9-32` | Defined in `buffers.py` with `td`/`gae` fields |
| 15 | GAE computation omitted | `Closed_loop_training.py:80` | Implemented full GAE in `utils.py` |
| 16 | No termination handling | Various | Added `is_end_of_episode()` checks |
| 17 | No optimizer step for muscle | `Closed_loop_training.py:178-192` | Added `optimizer_muscle.step()` |
| 18 | Muscle `einsum` dimension mismatch | `Closed_loop_training.py:186` | Fixed tensor dimensions in `optimize_muscle_network()` |

## Training Output

```
[   10/100000] ExoR= -2.328 HumR=  0.527 | Loss: Exo=5546.7575 Hum=166.1953 Mus= 0.0006 | Steps=3989 | Time=29.57s ETA=1m 58s
```

- **ExoR**: Average exoskeleton reward
- **HumR**: Average human reward
- **Loss**: PPO losses for Exo/Human + Muscle MSE
- **Steps**: Total environment steps collected
- **Time/ETA**: Iteration timing estimates

## Checkpoints

Models are saved to `./checkpoints/` containing:
- All three network state dicts
- Optimizer states
- Current iteration number

## Logs

Training logs are saved to `./logs/` as CSV files with columns:
`iteration, exo_reward, human_reward, muscle_loss, exo_loss, human_loss, episode_length`
