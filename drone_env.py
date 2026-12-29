"""매단 짐을 옮기는 드론의 간단한 시뮬레이션.

위에서 내려다본 앞뒤(x)·좌우(y) 움직임만 다룹니다. 높이는 PX4가 유지한다고 봅니다.

모델이 하는 일
    입력: 목표까지의 거리, 드론 속도, 최근 2초 동안의 속도·기울기·명령
    출력: 속도 명령을 얼마나 바꿀지 (0.1초마다 한 번)

짐의 각도를 재는 센서가 없으므로 모델에게 짐의 각도를 알려주지 않습니다.
모델은 드론이 짐에 끌리지 않으려고 기울어지는 정도를 보고 흔들림을 짐작해야 합니다.
기존 입력값 122개에서 IMU 가속도 센서 값도 입력값으로 추가해보겠음!!!!
"""

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv

G = 9.81
DT = 0.1             # 명령 간격(초). WiFi로 1초에 10번 보낸다고 가정
SUBSTEPS = 5         # 명령 한 번 동안 물리 계산을 나눠서 하는 횟수
EPISODE_STEPS = 120  # 한 번의 비행 = 12초
HISTORY = 20         # 모델이 기억하는 과거 = 2초
MAX_SPEED = 1.5      # 속도 명령의 최댓값(m/s)
COMMAND_STEP = 0.2   # 속도 명령이 0.1초에 바뀔 수 있는 최대 크기(m/s)
MAX_ACCEL = 3.0      # 드론이 낼 수 있는 수평 가속도(m/s^2)

SWING_WEIGHT = 10.0   # 점수에서 흔들림을 얼마나 크게 볼지 (클수록 얌전하게 비행)

# 도착 판정 기준
GOAL_RADIUS = 0.25     # 목표에서 25cm 안
GOAL_SWING_DEG = 5.0   # 흔들림 5도 이하

# 비행마다 이 범위에서 무작위로 고릅니다.
# 실제 드론의 값을 정확히 몰라도 통하는 모델을 만들기 위해서입니다.
# 조립이 끝나면 drone_mass를 실제 무게에 맞춰 바꾸세요.
RANGES = {
    "drone_mass": (0.8, 1.2),       # 드론 무게(kg), 배터리 포함 (추정값)
    "payload_mass": (0.05, 0.15),   # 짐 무게(kg)
    "rope": (0.6, 1.2),             # 줄 길이(m)
    "vel_gain": (1.5, 3.0),         # PX4가 속도 명령을 따라가는 세기
    "tilt_delay": (0.10, 0.25),     # 드론이 기울어지는 데 걸리는 시간(초)
    "goal_distance": (1.5, 4.0),    # 목표까지 거리(m)
}


class DronePayloadEnv(VecEnv):
    """드론 num_envs대를 한꺼번에 계산합니다. 배열의 첫 번째 축이 드론 번호입니다."""

    def __init__(self, num_envs=64, payload=True, seed=0, use_accel=False):
        self.payload = payload
        self.use_accel = use_accel
        step_size = 8 if use_accel else 6
        self.rng = np.random.default_rng(seed)
        obs_size = 2 + HISTORY * step_size
        super().__init__(
            num_envs,
            spaces.Box(-np.inf, np.inf, (obs_size,), np.float32),
            spaces.Box(-1.0, 1.0, (2,), np.float32),
        )
        n = num_envs
        self.params = {k: np.zeros((n, 1)) for k in RANGES}
        self.pos = np.zeros((n, 2))         # 드론 위치
        self.vel = np.zeros((n, 2))         # 드론 속도
        self.acc = np.zeros((n, 2))         # 드론이 기울어져 내는 가속도
        self.swing = np.zeros((n, 2))       # 짐이 드론 바로 아래에서 벗어난 거리
        self.swing_vel = np.zeros((n, 2))
        self.goal = np.zeros((n, 2))
        self.flow_bias = np.zeros((n, 2))   # 속도 센서의 치우침
        self.delay = np.zeros(n, dtype=int)  # 통신 지연 (명령 1~2개 = 0.1~0.2초)
        self.commands = np.zeros((n, 3, 2))  # 아직 도착하지 않은 명령들
        self.history = np.zeros((n, HISTORY, step_size))
        self.command = np.zeros((n, 2))     # 지금 보내는 속도 명령
        self.accel_avg = np.zeros((n, 2))    # 평균 가속도 저장 칸 할당
        self.last_action = np.zeros((n, 2))
        self.steps = np.zeros(n, dtype=int)
        self.episode_return = np.zeros(n)

    # ---------- 비행 시작 ----------
    def _reset(self, idx):
        k = len(idx)
        if k == 0:
            return
        for name, (low, high) in RANGES.items():
            self.params[name][idx, 0] = self.rng.uniform(low, high, k)
        if not self.payload:
            self.params["payload_mass"][idx] = 0.0
        angle = self.rng.uniform(0, 2 * np.pi, k)
        direction = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        self.goal[idx] = direction * self.params["goal_distance"][idx]
        for a in (self.pos, self.vel, self.acc, self.swing, self.swing_vel,
                  self.commands, self.command, self.history, self.last_action, self.accel_avg):
            a[idx] = 0.0
        if self.payload:  # 출발할 때도 짐이 조금 흔들리고 있음
            self.swing[idx] = self.rng.normal(0, 0.03, (k, 2))
        self.flow_bias[idx] = self.rng.normal(0, 0.02, (k, 2))
        self.delay[idx] = self.rng.integers(1, 3, k)
        self.steps[idx] = 0
        self.episode_return[idx] = 0.0

    def reset(self):
        self._reset(np.arange(self.num_envs))
        return self._observe()

    # ---------- 모델이 보는 값 ----------
    def _measured_velocity(self):
        noise = self.rng.normal(0, 0.03, self.vel.shape)
        return self.vel + self.flow_bias + noise

    def _measured_tilt(self):
        """FC가 알려주는 기울기를 가속도(m/s^2)로 나타낸 값. 오차는 약 0.2도."""
        return self.acc + self.rng.normal(0, 0.035, self.acc.shape)

    def _measured_accel(self):
        """가속도 센서"""
        return self.accel_avg + self.rng.normal(0, 0.01, self.accel_avg.shape) # 약간의 오차를 더함

    def _observe(self):
        to_goal = self.goal - self.pos + self.rng.normal(0, 0.02, self.pos.shape)
        return np.concatenate(
            [to_goal, self.history.reshape(self.num_envs, -1)], axis=1
        ).astype(np.float32)

    # ---------- 0.1초 진행 ----------
    def step_async(self, actions):
        self.actions = np.clip(actions, -1, 1).astype(float)

    def step_wait(self):
        action = self.actions
        self.commands = np.roll(self.commands, 1, axis=1)
        self.command = self.command + action * COMMAND_STEP
        speed = np.linalg.norm(self.command, axis=1, keepdims=True)
        self.command *= np.minimum(1.0, MAX_SPEED / np.maximum(speed, 1e-6))
        self.commands[:, 0] = self.command
        self._physics(self.commands[np.arange(self.num_envs), self.delay])

        self.history = np.roll(self.history, -1, axis=1)
        self.history[:, -1, :2] = self._measured_velocity()
        self.history[:, -1, 2:4] = self._measured_tilt()
        self.history[:, -1, -2:] = self.command
        if self.use_accel:
            self.history[:, -1, 4:6] = self._measured_accel()

        reward = self._reward(action)
        self.last_action = action
        self.steps += 1
        self.episode_return += reward

        info_now = self.measure()
        obs = self._observe()
        done = self.steps >= EPISODE_STEPS
        infos = [{} for _ in range(self.num_envs)]
        if done.any():
            for i in np.flatnonzero(done):
                infos[i] = {
                    "terminal_observation": obs[i],
                    "TimeLimit.truncated": True,
                    "episode": {"r": self.episode_return[i], "l": int(self.steps[i]), "t": 0},
                    "is_success": bool(info_now["arrived"][i]),
                }
            self._reset(np.flatnonzero(done))
            obs[done] = self._observe()[done]
        return obs, reward.astype(np.float32), done, infos

    def _physics(self, command):
        p = self.params
        h = DT / SUBSTEPS
        stiffness = G / p["rope"]
        pull_ratio = p["payload_mass"] / p["drone_mass"]
        total_sum = np.zeros_like(self.vel)
        for _ in range(SUBSTEPS):
            # PX4: 속도 오차에 비례해 드론을 기울임
            wanted = p["vel_gain"] * (command - self.vel)
            size = np.linalg.norm(wanted, axis=1, keepdims=True)
            wanted *= np.minimum(1.0, MAX_ACCEL / np.maximum(size, 1e-6))
            self.acc += (wanted - self.acc) * h / p["tilt_delay"]
            # 짐이 줄을 통해 드론을 잡아당김
            total = self.acc + pull_ratio * stiffness * self.swing
            total_sum += total
            self.vel += total * h
            self.pos += self.vel * h
            # 짐: 드론이 가속하면 반대로 밀리는 진자 (작은 각도 근사)
            if self.payload:
                self.swing_vel += (-stiffness * self.swing - total
                                   - 0.1 * self.swing_vel) * h
                self.swing += self.swing_vel * h
        self.accel_avg = total_sum / SUBSTEPS

    def swing_degrees(self):
        ratio = np.linalg.norm(self.swing, axis=1) / self.params["rope"][:, 0]
        return np.degrees(np.arctan(ratio))

    def measure(self):
        """채점용 실제 값. 모델에게는 알려주지 않습니다."""
        distance = np.linalg.norm(self.goal - self.pos, axis=1)
        swing = self.swing_degrees()
        arrived = (distance < GOAL_RADIUS) & (swing < GOAL_SWING_DEG)
        return {"distance": distance, "swing": swing, "arrived": arrived}

    # ---------- 점수 ----------
    def _reward(self, action):
        """모델은 이 점수를 높이는 쪽으로 배웁니다. 숫자를 바꾸며 실험해 보세요."""
        m = self.measure()
        distance, swing = m["distance"], np.radians(m["swing"])
        change = np.linalg.norm(action - self.last_action, axis=1)
        return 0.1 * (
            -0.5 * distance            # 목표에서 멀수록 감점
            + 1.0 * np.exp(-((distance / 0.2) ** 2))  # 목표에 붙어 있으면 가점
            - SWING_WEIGHT * swing              # 짐이 흔들리면 감점
            - 0.05 * change             # 명령이 갑자기 바뀌면 감점
        )

    # ---------- Stable-Baselines3가 요구하는 함수 ----------
    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs)] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs
