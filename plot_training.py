# plot_training.py
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import argparse

def plot_training_curves(log_file, save_fig=True, smooth_window=10):
    """
    读取训练日志 CSV 文件，绘制奖励曲线和损失曲线。

    Args:
        log_file: 日志文件路径（如 logs/training_20250101_143022.log）
        save_fig: 是否保存图片
        smooth_window: 平滑窗口大小（用于绘制移动平均）
    """
    df = pd.read_csv(log_file)

    # 创建子图
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training Curves - Human-Exoskeleton PPO', fontsize=16)

    # 1. 奖励曲线
    ax1 = axes[0, 0]
    ax1.plot(df['iteration'], df['exo_reward'], alpha=0.5, color='blue', label='Exo (raw)')
    ax1.plot(df['iteration'], df['human_reward'], alpha=0.5, color='green', label='Human (raw)')

    # 平滑曲线
    if len(df) >= smooth_window:
        exo_smooth = df['exo_reward'].rolling(smooth_window).mean()
        human_smooth = df['human_reward'].rolling(smooth_window).mean()
        ax1.plot(df['iteration'], exo_smooth, linewidth=2, color='darkblue', label='Exo (smooth)')
        ax1.plot(df['iteration'], human_smooth, linewidth=2, color='darkgreen', label='Human (smooth)')

    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Average Reward')
    ax1.set_title('Reward per Iteration')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. PPO 损失曲线
    ax2 = axes[0, 1]
    ax2.plot(df['iteration'], df['exo_loss'], alpha=0.7, label='Exo Loss')
    ax2.plot(df['iteration'], df['human_loss'], alpha=0.7, label='Human Loss')
    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Loss')
    ax2.set_title('PPO Policy Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')  # 对数坐标更好观察下降趋势

    # 3. 肌肉网络损失
    ax3 = axes[1, 0]
    ax3.plot(df['iteration'], df['muscle_loss'], color='red', alpha=0.7)
    ax3.set_xlabel('Iteration')
    ax3.set_ylabel('Loss')
    ax3.set_title('Muscle Network Loss (MSE)')
    ax3.grid(True, alpha=0.3)

    # 4. 回合长度
    ax4 = axes[1, 1]
    ax4.plot(df['iteration'], df['episode_length'], color='purple', alpha=0.7)
    ax4.set_xlabel('Iteration')
    ax4.set_ylabel('Steps')
    ax4.set_title('Episode Length')
    ax4.set_ylim(0, 1050)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_fig:
        fig_path = log_file.replace('.log', '_curves.png')
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {fig_path}")

    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--log', type=str, required=True,
        help='Path to training log CSV file'
    )
    parser.add_argument(
        '--smooth', type=int, default=10,
        help='Smoothing window size'
    )
    args = parser.parse_args()

    plot_training_curves(args.log, smooth_window=args.smooth)