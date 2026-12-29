"""강화학습(PPO)으로 모델을 학습합니다.

    python train.py --stage 1    짐 없이 목표 지점까지 이동
    python train.py --stage 2    짐을 매달고 덜 흔들면서 이동
"""

import argparse
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from drone_env import DronePayloadEnv


class Progress(BaseCallback):
    """학습이 잘 되고 있는지 한 줄씩 보여줍니다."""

    def __init__(self, total):
        super().__init__()
        self.total = total
        self.next_print = 0
        self.start = time.time()

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        if self.num_timesteps < self.next_print:
            return
        self.next_print = self.num_timesteps + self.total // 12
        episodes = self.model.ep_info_buffer
        if episodes:
            score = sum(e["r"] for e in episodes) / len(episodes)
            success = 100 * sum(self.model.ep_success_buffer) / len(self.model.ep_success_buffer)
            print(f"{100 * self.num_timesteps / self.total:4.0f}%  "
                  f"평균 점수 {score:6.2f}  도착 성공 {success:3.0f}%  "
                  f"({time.time() - self.start:.0f}초)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--steps", type=int, default=None, help="학습량 (기본: 1단계 100만, 2단계 400만)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="", help="accel")
    parser.add_argument("--accel", action="store_true", help="가속도 입력 사용")
    args = parser.parse_args()
    if args.accel and not args.tag:
        args.tag = "accel"
    steps = args.steps or {1: 1_000_000, 2: 4_000_000}[args.stage]

    torch.set_num_threads(2)  # 작은 신경망이라 CPU 2개면 충분
    env = DronePayloadEnv(num_envs=128, payload=args.stage == 2, seed=args.seed, use_accel=args.accel)
    model = PPO(
        "MlpPolicy", env,
        n_steps=128, batch_size=2048, n_epochs=5,
        learning_rate=lambda left: 5e-5 + 5e-4 * left,  # 뒤로 갈수록 조금씩 배움
        gamma=0.98, gae_lambda=0.95, ent_coef=0.0,
        policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.0),
        stats_window_size=200, seed=args.seed, device="cpu",
    )
    print(f"{args.stage}단계 학습 시작 ({steps:,}번 연습)")
    model.learn(steps, callback=Progress(steps))

    Path("models").mkdir(exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    path = f"models/stage{args.stage}{suffix}.zip"
    model.save(path)
    print(f"저장했습니다: {path}\n이제 python evaluate.py --stage {args.stage} 를 실행하세요.")


if __name__ == "__main__":
    main()
