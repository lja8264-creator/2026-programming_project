# 2026-programming_project
MORAI · ROS 2 기반 도심·고속도로·터널·자율주차 통합 자율주행 프로젝트

---

## 팀 역할 분담

| 담당자 | 파트 | 담당 디렉터리 | 세부 시나리오 |
|---|---|---|---|
| **정승원** | **인지 (Perception & Localization)** | `perception/lidar/`, `perception/camera/`, `perception/traffic_light/`, `perception/localization/`, `perception/parking_ui/` | ① LiDAR 3D 점군·객체 추적 ② 카메라 신호등·표지판 인식 & 주차 UI ③ 터널 GPS 음영 측위(DR)·BEV 차선 인식 |
| **이도겸** | **판단 (Decision & Planning)** | `planning/global_path/`, `planning/lattice/`, `planning/fsm/` | ① MGeo 전역·Lattice 지역 회피 ② 고속도로 합류·톨게이트·회전교차로 양보 ③ 신호등 FSM·주차 미션 전환 |
| **김형준** | **제어 (Control & Parking RL)** | `control/pure_pursuit/`, `control/pid/`, `parking_rl/` | ① Pure Pursuit·곡률 프리뷰 ② 종방향 PID·독립 안전 제동·터널 믹싱 ③ `v1.8 Pure SAC` 자율 후진주차 |

---

## 저장소 구조

```text
2026-programming_project/
├── perception/                 # [정승원] 인지 및 측위
│   ├── lidar/                  # LiDAR 버스트 수신, 장애물 검출/추적, RViz 표시
│   ├── camera/                 # 차선/주차공간 검출 및 터널 Camera-5 BEV 차선 인식
│   ├── traffic_light/          # YOLO 신호등(6클래스)·표지판 인식 및 morai_traffic_light
│   ├── localization/           # GNSS+IMU 측위, 터널 음영 DR, vehicle_state_interface_msgs
│   └── parking_ui/             # 주차장 UI(parking_gui.py), 랩 경로 생성(lot_lap.py)
├── planning/                   # [이도겸] 판단 및 경로 계획
│   ├── global_path/            # MGeo 전역 경로 계획 및 지도 발행
│   ├── lattice/                # Lattice 지역 회피 + morai_merge(합류/회전교차로 양보)
│   └── fsm/                    # 교차로 신호등 FSM 및 주차 미션 전환/UI
├── control/                    # [김형준] 차량 제어 및 안전 제동
│   ├── pure_pursuit/           # 횡방향 추종, 고속 커브 감속, 터널 제어권 믹싱
│   └── pid/                    # 종방향 PID 브리지 및 morai_common 안전 제동 모듈
├── parking_rl/                 # [김형준] v1.8 Pure SAC 후진주차 (관측/PBRS 보상/실행)
├── bringup/                    # 공용 ROS 2 launch, 파라미터 config, RViz, 실행 스크립트
└── docs/                       # 알고리즘 동작 원리(ALGORITHMS_KO.md) 및 역할 분배 문서
```

자세한 알고리즘 동작 원리는 [docs/ALGORITHMS_KO.md](docs/ALGORITHMS_KO.md), 파일별 상세 분배는 [docs/ROLE_DISTRIBUTION_KO.md](docs/ROLE_DISTRIBUTION_KO.md)를 참고하세요.
