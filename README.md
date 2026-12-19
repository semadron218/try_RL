# 매단 짐을 덜 흔들며 옮기는 드론

줄에 짐을 매단 드론은 빨리 움직일수록 짐이 크게 흔들립니다.
이 프로젝트는 **강화학습(PPO)** 으로 목표 지점까지 **빠르게, 덜 흔들면서** 가는 방법을 학습합니다.

모델은 "어느 방향으로 얼마나 빨리 갈지"만 정하고, 자세와 모터 제어는 비행 프로그램 [PX4](https://px4.io)가 맡습니다.

```
목표까지 거리, 속도, 기울기  →  강화학습 모델  →  속도 명령  →  PX4  →  모터
```

## 진행 상황

- [x] 1단계: 짐 없이 목표 지점까지 이동 (학습)
- [x] 2단계: 짐을 매달고 이동 (학습)
- [x] 3단계-1: Gazebo의 PX4 가상 드론을 모델로 조종 (짐 없음)
- [ ] 3단계-2: 가상 드론에 짐을 매달고 비교
- [ ] 4단계: 실제 드론에서 비교

## 결과

### 짐을 매달고 이동 (간단한 시뮬레이션, 500번 비행)

| 조종 방식 | 도착 성공 | 도착 시간 | 최대 흔들림 |
|---|---|---|---|
| **강화학습 모델** | 100% | **3.9초** | **9.0도** |
| 일반 제어 (잘 맞춘 값) | 100% | 5.2초 | 9.3도 |
| 일반 제어 (기본값) | 88% | 7.1초 | 17.4도 |

흔들림은 비슷하게 유지하면서, 잘 맞춘 일반 제어보다 약 25% 빨리 도착합니다.

![짐을 매달았을 때의 결과](results/stage2.png)

### PX4 가상 드론 조종 (짐 없음)

3m 간격의 목표 4곳을 차례로 비행했습니다. 모두 2.9~3.0초에 도착했고, 마지막 오차는 3~6cm였습니다.

![PX4 가상 드론 비행 결과](results/px4_rl_stage1.png)

## 설치

Python 3.10 이상이 필요합니다. macOS(애플 실리콘, Python 3.11)에서 확인했습니다.

```sh
git clone https://github.com/semadron218/try_RL.git
cd try_RL
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 사용법

학습된 모델이 들어 있어 결과부터 볼 수 있습니다.

```sh
python evaluate.py --stage 2      # 일반 제어와 비교하고 그래프 저장
python train.py --stage 2         # 직접 학습 (컴퓨터에 따라 몇 분)
```

`--stage 1`은 짐 없이, `--stage 2`는 짐을 매단 경우입니다. 다시 학습하면 `models/`의 모델을 덮어씁니다.

### PX4 가상 드론 조종하기

[PX4 개발 환경](https://docs.px4.io/main/en/dev_setup/dev_env.html)과 Gazebo가 필요합니다.

```sh
# 터미널 A: PX4-Autopilot 폴더에서
make px4_sitl gz_x500

# 터미널 B: 이 폴더에서
python fly_px4.py                        # 모델로 사각형 비행
python fly_px4.py --controller px4       # 같은 길을 PX4 위치 제어로
python fly_px4.py --goals 3,0 -2,2 0,0   # 목표 직접 지정 (북쪽 m, 동쪽 m)
```

## 파일

| 파일 | 내용 |
|---|---|
| `drone_env.py` | 드론과 짐의 움직임, 점수 규칙 |
| `train.py` | 모델 학습 |
| `evaluate.py` | 일반 제어와 비교 |
| `fly_px4.py` | 모델로 PX4 가상 드론 조종 |
| `models/` | 학습된 모델 |
| `results/` | 결과 그래프 |

## 모델

- **입력:** 목표까지의 거리, 최근 2초 동안의 속도·기울기·명령 (숫자 122개)
- **출력:** 앞뒤·좌우 속도 명령을 얼마나 바꿀지 (0.1초마다)
- **신경망:** 128칸짜리 층 2개
- **점수:** 목표에 가까우면 가점, 짐이 흔들리거나 명령이 급하게 바뀌면 감점

짐의 각도는 입력에 없습니다. 실제 드론에 그 각도를 재는 센서가 없어서, 모델이 최근 움직임으로 짐작합니다.
드론 무게, 짐 무게, 줄 길이, 통신 지연은 비행마다 무작위로 바꿔서 학습합니다.

실험해 볼 값은 `drone_env.py`에 있습니다.

- `SWING_WEIGHT`: 크게 하면 얌전하게, 작게 하면 급하게 날아갑니다.
- `RANGES`: 무게와 줄 길이의 범위

## 드론 구성

7인치 프레임 · MicoAir743 V2 · 55A AM32 ESC · 2807 1300KV 모터 · 7040 프로펠러 · 6S 1500mAh 배터리 · MTF-01 옵티컬 플로우/라이다 · ESP32

## 한계

- 학습용 시뮬레이션은 수평 움직임만 계산하고, 바람과 높이 변화는 넣지 않았습니다.
- 표의 "일반 제어"는 PX4 위치 제어를 단순하게 만든 것입니다.
- 드론 무게와 응답 속도는 추정값입니다.

> **주의:** `fly_px4.py`는 가상 드론 전용입니다. 실제 드론에 쓰려면 비상 정지와 비행 구역 제한 같은 안전장치가 먼저 필요합니다.

## 사용한 도구

[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) · [PyTorch](https://pytorch.org) · [Gymnasium](https://gymnasium.farama.org) · [PX4](https://github.com/PX4/PX4-Autopilot) · [Gazebo](https://gazebosim.org) · [pymavlink](https://github.com/ArduPilot/pymavlink)
