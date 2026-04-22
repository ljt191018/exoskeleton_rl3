# run_training.py
import os
import sys
import argparse

# 确保项目根目录在 sys.path 中，避免导入问题
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main import train
from config import MAX_ITERATION, NUM_AGENT, ENV_BACKEND, MYOSUITE_ENV_NAME, MYOSUITE_EXO_RATIO


def run():
    # 构造一个简单的命名空间对象，模拟命令行参数
    class Args:
        seed = 42
        max_iterations = 100  # 先跑 100 次看看效果
        checkpoint = None
        num_agents = 2  # 并行环境数
        lr = 1e-4
        no_save = False
        log_interval = 10
        save_interval = 100
        backend = 'myosuite'  # 使用 MyoSuite
        env_name = 'myoLegWalk-v0'
        exo_ratio = 0.3
        target_speed = 1.25

    args = Args()

    # 直接调用训练函数
    trainer = train(args)


if __name__ == '__main__':
    run()