"""학습한 모델로 PX4 가상 드론(Gazebo)을 조종합니다.

먼저 다른 터미널에서 가상 드론을 켜 두세요 (make px4_sitl gz_x500).

    python fly_px4.py                       강화학습 모델로 사각형 비행
    python fly_px4.py --controller px4      같은 길을 PX4 기본 위치 제어로 비행
    python fly_px4.py --goals 3,0 0,0       목표를 직접 지정 (북쪽 m, 동쪽 m)

시뮬레이션 전용입니다. 이 컴퓨터 안의 가상 드론에만 연결합니다.
실제 드론에는 비상 정지, 비행 구역 제한 등을 추가하기 전까지 쓰지 마세요.
"""

import argparse
import csv
import math
import re
import time
from pathlib import Path

import numpy as np
from pymavlink import mavutil
from stable_baselines3 import PPO

from drone_env import COMMAND_STEP, DT, EPISODE_STEPS, G, GOAL_RADIUS, HISTORY, MAX_SPEED

mav = mavutil.mavlink
ADDRESS = "udpin:127.0.0.1:14540"
GEOFENCE = 15.0  # 출발점에서 이보다 멀어지면 바로 착륙(m)


class Drone:
    """PX4와 MAVLink로 대화합니다. 좌표는 x=북쪽, y=동쪽, z=아래쪽(m)입니다."""

    def __init__(self):
        self.link = mavutil.mavlink_connection(ADDRESS, source_system=255)
        self.pos = self.vel = None
        self.tilt = np.zeros(2)
        self.yaw = None
        self.armed = False
        self.mode = None
        self.messages = {}  # PX4가 보낸 안내문 (같은 말은 한 번만 출력)
        self.last_heartbeat = 0.0
        self.last_position = 0.0
        self.clock = 0.0  # 드론의 시계(초). 컴퓨터가 느리면 실제 시간보다 천천히 감

    def connect(self):
        print("가상 드론을 찾는 중...")
        if self.link.wait_heartbeat(timeout=15) is None:
            raise SystemExit("가상 드론을 찾지 못했습니다. 다른 터미널에서 PX4를 켰는지 확인하세요.")
        for message in (mav.MAVLINK_MSG_ID_LOCAL_POSITION_NED, mav.MAVLINK_MSG_ID_ATTITUDE):
            self.command(mav.MAV_CMD_SET_MESSAGE_INTERVAL, message, 20_000)  # 1초에 50번
        self.wait(lambda: self.pos is not None and self.yaw is not None, 20,
                  "드론의 위치가 들어오지 않습니다.")
        print("연결됐습니다.")

    def command(self, number, *params):
        params = list(params) + [0] * (7 - len(params))
        self.link.mav.command_long_send(
            self.link.target_system, self.link.target_component, number, 0, *params)

    def update(self):
        """도착한 메시지를 모두 읽고, 1초에 한 번 살아 있다는 신호를 보냅니다."""
        now = time.time()
        if now - self.last_heartbeat > 1.0:
            self.link.mav.heartbeat_send(
                mav.MAV_TYPE_GCS, mav.MAV_AUTOPILOT_INVALID, 0, 0, mav.MAV_STATE_ACTIVE)
            self.last_heartbeat = now
        while (m := self.link.recv_match(blocking=False)) is not None:
            kind = m.get_type()
            if kind == "LOCAL_POSITION_NED":
                self.pos = np.array([m.x, m.y, m.z])
                self.vel = np.array([m.vx, m.vy, m.vz])
                self.last_position = now
                self.clock = m.time_boot_ms / 1000
            elif kind == "ATTITUDE":
                self.yaw = m.yaw
                self.tilt = tilt_to_accel(m.roll, m.pitch, m.yaw)
            elif kind == "HEARTBEAT" and m.autopilot == mav.MAV_AUTOPILOT_PX4:
                self.armed = bool(m.base_mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
                self.mode = (m.custom_mode >> 16) & 0xFF
            elif kind == "STATUSTEXT" and m.severity <= mav.MAV_SEVERITY_WARNING:
                if m.text not in self.messages:
                    print(f"  [PX4] {m.text}")
                self.messages[m.text] = now

    def wait(self, ready, seconds, error, every=lambda: None):
        end = time.time() + seconds
        while time.time() < end:
            self.update()
            if ready():
                return
            every()
            time.sleep(0.05)
        raise RuntimeError(error)

    def send(self, height, xy=None, velocity=None, yaw=0.0):
        """높이는 항상 PX4가 지키고, 수평은 위치(xy) 또는 속도(velocity)로 명령합니다."""
        ignore = (mav.POSITION_TARGET_TYPEMASK_VZ_IGNORE
                  | mav.POSITION_TARGET_TYPEMASK_AX_IGNORE | mav.POSITION_TARGET_TYPEMASK_AY_IGNORE
                  | mav.POSITION_TARGET_TYPEMASK_AZ_IGNORE
                  | mav.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE)
        x = y = vx = vy = 0.0
        if velocity is None:
            x, y = map(float, xy)
            ignore |= mav.POSITION_TARGET_TYPEMASK_VX_IGNORE | mav.POSITION_TARGET_TYPEMASK_VY_IGNORE
        else:
            vx, vy = map(float, velocity)
            ignore |= mav.POSITION_TARGET_TYPEMASK_X_IGNORE | mav.POSITION_TARGET_TYPEMASK_Y_IGNORE
        self.link.mav.set_position_target_local_ned_send(
            0, self.link.target_system, self.link.target_component,
            mav.MAV_FRAME_LOCAL_NED, ignore, x, y, -height, vx, vy, 0, 0, 0, 0, yaw, 0)

    def takeoff(self, height):
        home, yaw = self.pos[:2].copy(), self.yaw
        ground = -self.pos[2]
        target = ground + height
        hold = lambda: self.send(target, xy=home, yaw=yaw)
        for _ in range(30):  # 오프보드 모드로 바꾸기 전에 명령이 먼저 흐르고 있어야 함
            self.update()
            hold()
            time.sleep(0.05)

        last = [0.0]

        def start():
            hold()
            if time.time() - last[0] > 1.0:
                if self.mode != 6:
                    self.command(mav.MAV_CMD_DO_SET_MODE, mav.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 6)
                else:
                    self.command(mav.MAV_CMD_COMPONENT_ARM_DISARM, 1)
                last[0] = time.time()

        print("이륙 준비 중입니다. 최대 2분까지 기다립니다.")
        clock, began = self.clock, time.time()
        try:
            self.wait(lambda: self.armed and self.mode == 6, 120, "시동이 걸리지 않습니다.", start)
        except RuntimeError as error:
            speed = (self.clock - clock) / (time.time() - began)
            recent = [text for text, at in self.messages.items() if time.time() - at < 30]
            raise RuntimeError(
                f"{error}\n  외부 조종 모드: {'예' if self.mode == 6 else f'아니요 (모드 번호 {self.mode})'}"
                f"\n  시동: {'예' if self.armed else '아니요'}"
                f"\n  가상 시간 속도: 실제의 {speed:.2f}배"
                f"\n  최근 PX4 안내: {' / '.join(recent) or '없음'}") from None
        print("이륙합니다.")
        self.wait(lambda: abs(-self.pos[2] - target) < 0.2 and abs(self.vel[2]) < 0.1, 30,
                  "목표 높이까지 올라가지 못했습니다.", hold)
        return home, target, yaw

    def land(self):
        print("착륙합니다.")
        for _ in range(3):
            self.command(mav.MAV_CMD_NAV_LAND)
            time.sleep(0.1)
        try:
            self.wait(lambda: not self.armed, 40, "착륙 확인이 안 됩니다.")
            print("착륙했습니다.")
        except RuntimeError as error:
            print(error)


def tilt_to_accel(roll, pitch, yaw):
    """기울어진 각도를 앞뒤·좌우로 밀리는 가속도(m/s^2)로 바꿉니다."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    down = max(cr * cp, 0.2)
    return -G * np.array([cr * sp * cy + sr * sy, cr * sp * sy - sr * cy]) / down


class Pilot:
    """drone_env.py에서 학습할 때와 똑같은 모양으로 값을 넣고 명령을 꺼냅니다."""

    def __init__(self, stage):
        path = Path(__file__).parent / f"models/stage{stage}.zip"
        if not path.exists():
            raise SystemExit(f"{path} 이 없습니다. 먼저 python train.py --stage {stage} 를 실행하세요.")
        skip = {"learning_rate": 0.0, "lr_schedule": 0.0, "clip_range": 0.2}
        self.model = PPO.load(path, device="cpu", custom_objects=skip)
        self.history = np.zeros((HISTORY, 6))
        self.command = np.zeros(2)

    def step(self, to_goal, velocity, tilt):
        self.history = np.roll(self.history, -1, axis=0)
        self.history[-1] = np.concatenate([velocity, tilt, self.command])
        obs = np.concatenate([to_goal, self.history.ravel()]).astype(np.float32)
        action, _ = self.model.predict(obs, deterministic=True)
        self.command = self.command + np.clip(action, -1, 1) * COMMAND_STEP
        speed = np.linalg.norm(self.command)
        if speed > MAX_SPEED:
            self.command *= MAX_SPEED / speed
        return self.command


def fly_to(drone, goal, home, height, yaw, pilot, log, start):
    """목표 하나로 12초 동안 비행합니다 (학습할 때와 같은 시간)."""
    arrived_at = None
    next_tick = drone.clock
    for step in range(EPISODE_STEPS):
        while True:  # 드론의 시계로 0.1초마다 한 번씩
            drone.update()
            if time.time() - drone.last_position > 1.0:
                raise RuntimeError("드론의 위치 정보가 끊겼습니다.")
            if drone.clock >= next_tick:
                break
            time.sleep(0.002)
        next_tick += DT
        if not drone.armed or drone.mode != 6:
            raise RuntimeError("PX4가 외부 조종을 멈췄습니다.")
        position = drone.pos[:2] - home
        if np.linalg.norm(position) > GEOFENCE:
            raise RuntimeError("허용 구역을 벗어났습니다.")

        to_goal = goal - position
        if pilot:
            drone.send(height, velocity=pilot.step(to_goal, drone.vel[:2], drone.tilt), yaw=yaw)
        else:
            drone.send(height, xy=home + goal, yaw=yaw)

        distance = np.linalg.norm(to_goal)
        if distance > GOAL_RADIUS:
            arrived_at = None
        elif arrived_at is None:
            arrived_at = step * DT
        log.append([drone.clock - start, *position, *goal, distance,
                    np.linalg.norm(drone.vel[:2]), -drone.pos[2]])
    if arrived_at is None:
        print(f"  목표 ({goal[0]:.0f}, {goal[1]:.0f}): 도착하지 못함, 남은 거리 {distance:.2f}m")
    else:
        print(f"  목표 ({goal[0]:.0f}, {goal[1]:.0f}): {arrived_at:.1f}초에 도착, "
              f"마지막 오차 {distance * 100:.0f}cm")


def save(log, name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(__file__).parent / "results"
    folder.mkdir(exist_ok=True)
    with open(folder / f"{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time", "north", "east", "goal_north", "goal_east", "distance", "speed", "height"])
        writer.writerows(log)
    d = np.array(log)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
    a.plot(d[:, 2], d[:, 1], label="drone")
    a.plot(d[:, 4], d[:, 3], "r*", markersize=12, label="goal")
    a.set(xlabel="East (m)", ylabel="North (m)", title="Path seen from above", aspect="equal")
    b.plot(d[:, 0] - d[0, 0], d[:, 5])
    b.axhline(GOAL_RADIUS, color="gray", linestyle="--", label=f"arrived (<{GOAL_RADIUS} m)")
    b.set(xlabel="Time (s)", ylabel="Distance to goal (m)", title=name)
    for ax in (a, b):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(folder / f"{name}.png", dpi=130)
    print(f"그래프를 저장했습니다: results/{name}.png")


def parse_goal(text):
    try:
        north, east = map(float, text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("목표는 3,0 처럼 쉼표로 적어 주세요")
    if math.hypot(north, east) > GEOFENCE - 3:
        raise argparse.ArgumentTypeError(f"목표는 출발점에서 {GEOFENCE - 3:.0f}m 안이어야 합니다")
    return np.array([north, east])


def main():
    parser = argparse.ArgumentParser()
    parser._negative_number_matcher = re.compile(r"^-[\d.]")  # 목표에 -3,0 같은 음수도 허용
    parser.add_argument("--controller", choices=["rl", "px4"], default="rl")
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1, help="사용할 모델")
    parser.add_argument("--height", type=float, default=2.5)
    parser.add_argument("--goals", type=parse_goal, nargs="+",
                        default=[np.array(g, float) for g in ((3, 0), (3, 3), (0, 3), (0, 0))])
    args = parser.parse_args()

    pilot = Pilot(args.stage) if args.controller == "rl" else None
    drone = Drone()
    drone.connect()
    log = []
    try:
        home, height, yaw = drone.takeoff(args.height)
        print("모델이 조종합니다." if pilot else "PX4 기본 제어로 비행합니다.")
        start = drone.clock
        for goal in args.goals:
            fly_to(drone, goal, home, height, yaw, pilot, log, start)
    except (RuntimeError, KeyboardInterrupt) as error:
        print(f"중단: {error or '사용자가 멈췄습니다.'}")
    finally:
        drone.land()
    if log:
        save(log, f"px4_{args.controller}" + (f"_stage{args.stage}" if pilot else ""))


if __name__ == "__main__":
    main()
