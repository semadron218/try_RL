"""학습한 모델을 일반 제어 방식과 비교하고 그래프를 저장합니다.

    python evaluate.py --stage 2

일반 제어: 남은 거리에 비례해 속도를 정하는 방식(P 제어). PX4 위치 제어의 기본 원리입니다.
  기본값      PX4의 위치 제어 기본값(0.95)에 최고 속도 1.5m/s
  잘 맞춘 값  이 시뮬레이션에서 값을 바꿔 보며 고른, 빠르면서 덜 흔들리는 설정
PX4는 여기에 가속을 부드럽게 하는 기능이 더 있으므로, 실제 PX4와의 비교는 Gazebo에서 해야 합니다.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO

from drone_env import COMMAND_STEP, DT, EPISODE_STEPS, GOAL_RADIUS, GOAL_SWING_DEG, MAX_SPEED, DronePayloadEnv


def p_control(gain, speed):
    """남은 거리 x gain 만큼의 속도를 내되, speed를 넘지 않음."""
    def policy(obs):
        v = gain * obs[:, :2]
        size = np.linalg.norm(v, axis=1, keepdims=True)
        wanted = v * np.minimum(1.0, speed / np.maximum(size, 1e-6))
        return np.clip((wanted - obs[:, -2:]) / COMMAND_STEP, -1, 1)
    return policy


def fly(policy, payload, flights, seed):
    """같은 조건의 비행을 flights번 하고 매 순간을 기록합니다."""
    env = DronePayloadEnv(flights, payload=payload, seed=seed)
    obs = env.reset()
    log = {"distance": [], "swing": []}
    for step in range(EPISODE_STEPS - 1):  # 마지막 걸음은 자동으로 초기화되므로 제외
        obs, _, _, _ = env.step(policy(obs))
        now = env.measure()
        for key in log:
            log[key].append(now[key])
    return {key: np.array(value) for key, value in log.items()}


def summarize(log):
    ok = (log["distance"] < GOAL_RADIUS) & (log["swing"] < GOAL_SWING_DEG)
    # 도착 시간: 이때부터 끝까지 계속 기준을 만족한 순간
    settled = np.flip(np.cumprod(np.flip(ok, 0), 0), 0).astype(bool)
    success = settled[-10:].all(axis=0)  # 마지막 1초 동안 기준을 만족
    first = settled.argmax(axis=0) * DT + DT
    return {
        "success": 100 * success.mean(),
        "time": first[success].mean() if success.any() else float("nan"),
        "max_swing": log["swing"].max(axis=0).mean(),
        "mean_swing": log["swing"].mean(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--flights", type=int, default=500)
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    payload = args.stage == 2

    path = Path(f"models/stage{args.stage}.zip")
    if not path.exists():
        raise SystemExit(f"{path} 이 없습니다. 먼저 python train.py --stage {args.stage} 를 실행하세요.")
    # 학습에만 쓰는 값은 읽지 않음 (Python 버전이 달라도 열리도록)
    skip = {"learning_rate": 0.0, "lr_schedule": 0.0, "clip_range": 0.2}
    model = PPO.load(path, device="cpu", custom_objects=skip)

    policies = {
        "RL model": lambda obs: model.predict(obs, deterministic=True)[0],
        "P control (tuned)": p_control(0.6, 0.75),
        "P control (default)": p_control(0.95, MAX_SPEED),
    }
    korean = {"RL model": "강화학습 모델", "P control (tuned)": "일반 제어 (잘 맞춘 값)",
              "P control (default)": "일반 제어 (기본값)"}

    print(f"{args.stage}단계, 무작위 조건에서 {args.flights}번 비행\n")
    fig, axes = plt.subplots(2 if payload else 1, 1, figsize=(8, 7 if payload else 4),
                             sharex=True, squeeze=False)
    t = np.arange(1, EPISODE_STEPS) * DT
    for name, policy in policies.items():
        log = fly(policy, payload, args.flights, args.seed)
        s = summarize(log)
        line = f"{korean[name]}: 도착 성공 {s['success']:.0f}%, 도착 시간 {s['time']:.1f}초"
        if payload:
            line += f", 최대 흔들림 {s['max_swing']:.1f}도, 평균 흔들림 {s['mean_swing']:.1f}도"
        print(line)
        axes[0, 0].plot(t, log["distance"].mean(axis=1), label=name)
        if payload:
            axes[1, 0].plot(t, log["swing"].mean(axis=1), label=name)

    axes[0, 0].set_ylabel("Distance to goal (m)")
    if payload:
        axes[1, 0].set_ylabel("Payload swing (deg)")
    for ax in axes[:, 0]:
        ax.grid(alpha=0.3)
        ax.legend()
    axes[-1, 0].set_xlabel("Time (s)")
    axes[0, 0].set_title(f"Average of {args.flights} simulated flights")
    Path("results").mkdir(exist_ok=True)
    out = f"results/stage{args.stage}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"\n그래프를 저장했습니다: {out}")


if __name__ == "__main__":
    main()
