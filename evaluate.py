"""
evaluate.py - 评估训练好的 Human-Exoskeleton PPO 模型（每回合新建环境）
"""

import os
import sys
import argparse
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DEVICE, ENV_BACKEND, MYOSUITE_ENV_NAME, MYOSUITE_EXO_RATIO,
    MAX_EPISODE_LENGTH
)
from models import SimulationExoNN, SimulationHumanNN, MuscleNN
from env_manager import EnvManager
from utils import set_seed


class Evaluator:
    def __init__(self, checkpoint_path, backend=ENV_BACKEND, env_name=MYOSUITE_ENV_NAME,
                 exo_ratio=MYOSUITE_EXO_RATIO, seed=42, deterministic=True):
        self.backend = backend
        self.env_name = env_name
        self.exo_ratio = exo_ratio
        self.seed = seed
        self.deterministic = deterministic
        self.checkpoint_path = checkpoint_path

        # 临时创建一个环境管理器以获取维度信息
        tmp_manager = EnvManager(
            num_agents=1,
            backend=backend,
            env_name=env_name,
            exo_ratio=exo_ratio,
            seed=seed
        )
        self.num_human_states = tmp_manager.num_human_states
        self.num_exo_states = tmp_manager.num_exo_states
        self.num_human_actions = tmp_manager.num_human_actions
        self.num_exo_actions = tmp_manager.num_exo_actions
        self.num_dofs = tmp_manager.num_dofs
        self.num_muscles = tmp_manager.num_muscles
        self.num_muscle_related_dofs = tmp_manager.num_muscle_related_dofs
        tmp_manager.close()

        print(f"Observation dims: Human={self.num_human_states}, Exo={self.num_exo_states}")
        print(f"Action dims: Human={self.num_human_actions}, Exo={self.num_exo_actions}")
        print(f"Muscles: {self.num_muscles}, DoFs: {self.num_dofs}")

        # 构建网络
        self.exo_model = SimulationExoNN(self.num_exo_states, self.num_exo_actions).to(DEVICE)
        self.human_model = SimulationHumanNN(self.num_human_states, self.num_human_actions).to(DEVICE)
        self.muscle_model = MuscleNN(self.num_muscle_related_dofs, self.num_dofs, self.num_muscles).to(DEVICE)

        # 加载检查点
        print(f"Loading checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        self.exo_model.load_state_dict(checkpoint['exo_model_state'])
        self.human_model.load_state_dict(checkpoint['human_model_state'])
        self.muscle_model.load_state_dict(checkpoint['muscle_model_state'])
        iteration = checkpoint.get('iteration', 'unknown')
        print(f"Loaded checkpoint from iteration {iteration}")

        self.exo_model.eval()
        self.human_model.eval()
        self.muscle_model.eval()

    def run_episode(self, render=False, max_steps=MAX_EPISODE_LENGTH, episode_idx=0):
        # 每个回合创建独立的环境实例，并传入不同的种子
        env_seed = self.seed + episode_idx * 1000
        manager = EnvManager(
            num_agents=1,
            backend=self.backend,
            env_name=self.env_name,
            exo_ratio=self.exo_ratio,
            seed=env_seed
        )
        env = manager.envs[0]
        obs = env.reset()
        done = False
        step = 0
        total_reward_exo = 0.0
        total_reward_human = 0.0

        while not done and step < max_steps:
            state_exo = obs['exo']
            state_human = obs['human']

            with torch.no_grad():
                action_human = self.human_model.get_action(state_human, deterministic=self.deterministic)
                action_exo = self.exo_model.get_action(state_exo, deterministic=self.deterministic)

            env.set_human_actions(action_human)
            env.set_exo_actions(action_exo)

            muscle_torque = env.get_muscle_torques()
            desired_torque = env.get_desired_torques_human()
            mt = muscle_torque[:self.num_muscle_related_dofs]

            with torch.no_grad():
                mt_t = torch.tensor(mt, dtype=torch.float32, device=DEVICE).reshape(1, -1)
                dt_t = torch.tensor(desired_torque, dtype=torch.float32, device=DEVICE).reshape(1, -1)
                activation = self.muscle_model(mt_t, dt_t).cpu().numpy().flatten()

            env.set_activation_levels(activation)

            result = env.steps()
            done = result['done']
            total_reward_exo += result['exo_reward']
            total_reward_human += result['human_reward']
            step += 1

            if render:
                env.render()

            obs = env.get_observations()

        manager.close()

        # 推断终止原因
        if step >= max_steps:
            reason = 'timeout'
        elif hasattr(env, 'q') and env.q[1] < 0.5:
            reason = 'fall'
        else:
            reason = 'terminated'

        return {
            'steps': step,
            'exo_reward': total_reward_exo,
            'human_reward': total_reward_human,
            'done_reason': reason,
        }

    def evaluate(self, num_episodes=10, render=False, verbose=True):
        print(f"\n{'='*60}")
        print(f"Starting evaluation: {num_episodes} episodes")
        print(f"Policy mode: {'deterministic' if self.deterministic else 'stochastic'}")
        print(f"{'='*60}\n")

        all_steps, all_exo, all_human = [], [], []
        reasons = {'timeout': 0, 'fall': 0, 'terminated': 0}
        start_time = time.time()

        for ep in range(num_episodes):
            res = self.run_episode(render=render, episode_idx=ep)
            all_steps.append(res['steps'])
            all_exo.append(res['exo_reward'])
            all_human.append(res['human_reward'])
            reasons[res['done_reason']] += 1
            if verbose:
                print(f"Episode {ep+1:2d}: Steps={res['steps']:4d}, "
                      f"ExoR={res['exo_reward']:7.2f}, HumR={res['human_reward']:7.2f}, "
                      f"End: {res['done_reason']}")

        elapsed = time.time() - start_time

        stats = {
            'num_episodes': num_episodes,
            'avg_steps': np.mean(all_steps), 'std_steps': np.std(all_steps),
            'avg_exo_reward': np.mean(all_exo), 'std_exo_reward': np.std(all_exo),
            'avg_human_reward': np.mean(all_human), 'std_human_reward': np.std(all_human),
            'min_exo_reward': np.min(all_exo), 'max_exo_reward': np.max(all_exo),
            'min_human_reward': np.min(all_human), 'max_human_reward': np.max(all_human),
            'done_reasons': reasons,
            'elapsed_time': elapsed,
        }

        print(f"\n{'='*60}")
        print("Evaluation Summary")
        print(f"{'='*60}")
        print(f"Episodes completed:      {num_episodes}")
        print(f"Average steps:           {stats['avg_steps']:.1f} ± {stats['std_steps']:.1f}")
        print(f"Average Exo reward:      {stats['avg_exo_reward']:.3f} ± {stats['std_exo_reward']:.3f}")
        print(f"Average Human reward:    {stats['avg_human_reward']:.3f} ± {stats['std_human_reward']:.3f}")
        print(f"Exo reward range:        [{stats['min_exo_reward']:.2f}, {stats['max_exo_reward']:.2f}]")
        print(f"Human reward range:      [{stats['min_human_reward']:.2f}, {stats['max_human_reward']:.2f}]")
        print(f"Termination reasons:     Timeout={reasons['timeout']}, "
              f"Fall={reasons['fall']}, Other={reasons['terminated']}")
        print(f"Total time:              {elapsed:.2f} seconds")
        print(f"{'='*60}\n")

        return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--backend', type=str, default=ENV_BACKEND, choices=['custom', 'myosuite'])
    parser.add_argument('--env-name', type=str, default=MYOSUITE_ENV_NAME)
    parser.add_argument('--exo-ratio', type=float, default=MYOSUITE_EXO_RATIO)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--stochastic', action='store_true')
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()

    evaluator = Evaluator(
        checkpoint_path=args.checkpoint,
        backend=args.backend,
        env_name=args.env_name,
        exo_ratio=args.exo_ratio,
        seed=args.seed,
        deterministic=not args.stochastic
    )

    stats = evaluator.evaluate(
        num_episodes=args.episodes,
        render=args.render,
        verbose=not args.quiet
    )

    result_file = args.checkpoint.replace('.pt', '_eval.txt')
    with open(result_file, 'w') as f:
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Episodes: {stats['num_episodes']}\n")
        f.write(f"Avg Steps: {stats['avg_steps']:.1f} ± {stats['std_steps']:.1f}\n")
        f.write(f"Avg Exo Reward: {stats['avg_exo_reward']:.3f} ± {stats['std_exo_reward']:.3f}\n")
        f.write(f"Avg Human Reward: {stats['avg_human_reward']:.3f} ± {stats['std_human_reward']:.3f}\n")
        f.write(f"Termination: {stats['done_reasons']}\n")
    print(f"Results saved to {result_file}")


if __name__ == '__main__':
    main()