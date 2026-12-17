# MORAI 자율주행 시스템의 동작 원리

ROS 2 노드들이 센서 관측과 주행 경로를 교환하고, 차량 명령 브리지가 MORAI에 최종 명령을 보낸다.  
일반도로·교차로·회전교차로·고속도로에서는 **MGeo 지도 그래프 탐색 + Lattice 지역 경로 선택 + 20Hz 실행기 재검증 + Pure Pursuit / Speed PID 제어**를 사용하며, **후면주차의 마지막 기동**에서는 **순수 강화학습(`v1.8 Pure SAC`) 정책**이 현재 자세와 218차원 LiDAR·지도 관측을 보고 속도와 조향을 직접 결정한다.

---

## 1. 한 장으로 보는 전체 주행 파이프라인

```mermaid
flowchart LR
    M[MGeo 지도와 경유지] --> G[전역 경로 탐색<br>Dijkstra + 가우시안 평활화]
    L[LiDAR 점군<br>VLP-16 75패킷 버스트] --> O[지면 분리 · 3cm 노면 필터<br>클러스터링 · 칼만 추적]
    G --> P[Lattice 지역 경로 탐색<br>7개 오프셋 후보 + 충돌 Prefix]
    O --> P
    P --> E[20Hz 실행기 재검증<br>최신 센서 · 3.0m 차간거리 거버너]
    MG[고속도로 합류 · 회전교차로 양보<br>morai_merge / rear_yield] --> E
    S[교차로 신호 FSM · 도로 속도 모드] --> E
    E --> T[Pure Pursuit 조향 + Speed PID]
    V[차량 자세와 실측 속도] --> T
    T --> B[최종 제동 여유 판정<br>braking_envelope & 코스팅]
    B --> U[MORAI UDP 차량 명령]
```

핵심은 **“전역 계획(어디로 갈지)”과 “지역 선택(지금 부딪히지 않고 탈 곡선)”과 “실행 검증(20Hz 최신 센서 기준 제동·추종)”의 3계층 분리**다.  
전역 경로가 목적지까지 이어져 있어도, 느린 경로 탐색 사이클 사이에 전방에 장애물이 나타나면 **20Hz 실행기와 브리지 안전 envelope**가 즉시 속도를 줄이거나 정지시킨다.

---

## 2. 인지 · 라이다 점군에서 추적 객체까지

3D LiDAR(`VLP-16`)의 원시 점군을 받아 차량이 피하거나 따라가야 할 **2D 다각형(polygon)과 속도 벡터**로 바꾸는 단계다.

1. **스캔 왜곡 보정 (`motion_compensation.py`)**
   - 차량이 달리는 중에는 한 바퀴(`360°`) 스캔 안에서도 처음 찍힌 점과 마지막에 찍힌 점의 측정 시각이 다르다.
   - `PoseHistory.interpolate()`로 각 점의 측정 시각에 해당하는 차량 자세를 보간하고, `deskew()`로 모든 점을 스캔 기준 시각의 차량 좌표계로 되돌린다. [자세 이력과 스캔 보정](../src/morai_lidar_perception/morai_lidar_perception/motion_compensation.py)
2. **지면 분리 및 차체·노면 필터링 (`detection_core.py`)**
   - `detect()`가 유효 3D 점을 추리고 자차 차체 내부와 관심 영역 밖 점을 제거한다.
   - `voxelize()`로 점 개수를 다운샘플링한 뒤, `fit_ground()`와 `local_ground_mask()`로 지면 평면을 추정해 바닥 점을 분리한다.
   - 추가로 **노면·낮은 연석(약 `3cm` 이하) 클러스터가 장애물로 오인되는 것을 막기 위한 높이 필터**가 동작하며, 지면 위에 남은 점들을 `clusters()`로 묶어 외곽 다각형(convex hull / bounding box)을 만든다. [점군 검출 코드](../src/morai_lidar_perception/morai_lidar_perception/detection_core.py)
3. **칼만 필터 기반 객체 추적과 원시/추적 병합 (`obstacle_tracking.py`)**
   - `ObstacleTracker.update()`가 프레임 간 최근접 매칭을 통해 각 객체에 ID를 부여하고 위치·속도 벡터를 추정한다.
   - 회전교차로나 곡선 주행 중에는 LiDAR 클러스터가 쪼개져 순간 트래킹 속도가 `0`으로 튈 수 있으므로, 실행기·플래너에서는 원시 장애물(`/perception/lidar_obstacles`)과 추적 객체(`/perception/planning_obstacles`)를 `_merge_tracked_velocities()`로 매칭해 **속도 정보는 살리고 유령 중복 객체는 남기지 않도록** 결합한다. [객체 추적](../src/morai_lidar_perception/morai_lidar_perception/obstacle_tracking.py) · [제어용 입력의 지연 측정](INPUT_LATENCY_VALIDATION.md)

---

## 3. 판단 · 전역 경로와 Lattice 지역 회피

| 단계 | 핵심 함수 / 모듈 | 동작 원리 및 판단 기준 |
|---|---|---|
| **전역 도로 연결** | `Planner.match()`, `Planner.route()` | 차량 위치·방향을 MGeo 링크에 매칭한 뒤, 우선순위 큐 기반 **다익스트라(Dijkstra)**로 `거리 + 차선 변경 페널티`가 최소인 링크 순서를 찾는다. |
| **다중 경유지 연결** | `Planner.route_waypoint()` | `append_goals:=true` 모드에서 경유지 1 → 경유지 2 → 목적지를 순서대로 이어 붙인다. |
| **전역 경로 평활화** | `regularize_route()` | MGeo 링크 이음새의 직선 꺾임을 가우시안 필터(`sigma = 6.0m`)로 부드럽게 다듬어 고속·코너 오실레이션을 줄인다. |
| **후보 경로 생성** | `inspect_candidates()`, `frenet_curve()` | 기준 경로 좌우로 **7개 오프셋 후보**를 5차 다항식(Quintic Frenet) 곡선으로 생성한다. 전환 거리(`transition_m`)는 현재 속도와 목표 속도를 고려해 횡가속 제한 이내로 결정한다. |
| **후보 유효성 검증** | `LocalRouteSelector.validate()` | ① **곡률 제한(`STEERING_LIMIT`)** → ② **진입 오차(`ENTRY_MISMATCH`)** → ③ **현재 차체 점유(`CURRENT_BODY_OCCUPIED`)** → ④ **미래 궤적 충돌(`FULL_BODY_COLLISION`)** → ⑤ **도로 경계 포함(`OUTSIDE_MAPPED_ROAD`)** 순으로 전수 검사한다. |
| **충돌 전 안전 추종** | `checked_collision_prefix()` (`BRAKING_PREFIX`) | 전방 후보가 차선에 있는 앞차 때문에 `FULL_BODY_COLLISION`으로 막혀도 무조건 정지하지 않고, **충돌 직전까지 재검증된 안전 부분 경로(Prefix)**만 잘라 `obstacle_follow_gap_m (3.0m)` 차간거리로 앞차를 따라가며 감속/순항한다. |
| **차선 변경 후 복귀** | `swept_rejoin()`, `confirm_return()` | 장애물을 지난 뒤(`pass_station` 통과) 현재 횡위치에서 전역 경로로 돌아오는 대각선 합류 곡선 전체가 도로 경계와 기억된 장애물(`avoidance_blockers`)까지 피하는지 확인하고, `0.3초 / 3스캔` 이상 연속 안전할 때 복귀한다. |
| **20Hz 실행기 재검증** | `LocalPathExecutor._tick()` | 플래너(`5Hz` 내외)보다 빠른 **`20Hz`** 주기로 최신 상태·센서 기준 재검사를 수행한다. `ENTRY_MISMATCH` 시 재앵커링(`reanchor_local_path`), 갑작스런 장애물 출현 시 `checked_execution_prefix` 절단, 그리고 직접 경로 코리도 차간거리 거버너로 즉시 감속한다. |

실제 저장 장면에서 차는 중심선 옆 `3.81m`에 있었는데, 중심선 앞이 막혀 있어도 현재 위치에서 출발한 `16m`와 `20m` 대각선 복귀 후보는 검사를 통과했다. 차가 **실제로 지나갈 곡선 전체**를 확인하도록 설계한 이유다. [전역 탐색](../src/morai_navigation/morai_navigation/planner_core.py) · [지역 후보 선택](../src/morai_navigation/morai_navigation/local_route_core.py) · [실행 검증기](../src/morai_navigation/morai_navigation/local_path_executor.py) · [복귀 재생 기록](FINAL_OBSTACLE_REJOIN.md)

통합 주행에서 라이다·차량 상태 수신과 MORAI 객체 전달은 경로 계산과 별도 콜백에서 실행한다. 같은 객체 프레임을 다시 직렬화하지 않고 원본 수신 시각을 유지한다. 합류 기준 경로와 도로 형상 계산은 별도 프로세스에서 수행하고, 이미 계산한 도로 형상은 재사용한다.

일반 주행에서는 지역 경로 후보가 없어도 현재 LiDAR 점유와 차량 자세가 유효하고 전역 경로의 진행 구간이 충돌·도로 경계·조향 검사를 통과하면 해당 구간을 실행한다. 옆 차로에만 있는 객체는 이 경로를 차단하지 않는다. 합류 지점 전에 잘린 구간은 실행기에서 합류 구간 안으로 연장하지 않는다.

---

## 4. 제어 · 선택한 경로를 조향과 가감속으로 변환

### 4.1 횡방향 제어: Pure Pursuit + 곡률 보정 (`pursuit_geometry.py`)
1. 경로 위 현재 진행 위치에서 속도에 비례한 전방 주시 거리(Lookahead) $L = \min(L_{\max},\; L_{\text{base}} + t \cdot |v|)$ 를 구한다. (`curvature_lookahead` 활성화 시 전방 곡률이 큰 구간에서는 $L$을 적절히 줄여 코너 안쪽/바깥쪽 이탈을 방지한다.)
2. 차량 좌표계에서 목표점까지의 횡방향 오프셋 $y$를 이용해 목표 곡률을 계산한다:
   $$\kappa = \frac{2y}{L^2}$$
3. 고속 구간에서는 기준 경로 자체의 곡률과 횡·방향 오차를 보정해 조향 각도 $\delta = \arctan(\kappa \cdot \text{wheelbase})$ 를 산출하고 조향 변화율 제한(`steering_rate_per_second`) 내에서 명령을 보낸다. [조향 계산](../src/morai_navigation/morai_navigation/pursuit_geometry.py)

### 4.2 종방향 제어: Speed PID + 코스팅 + 제동 여유 판정 (`longitudinal_control.py`, `safety.py`)
- **`SpeedPID.update(target, actual, stamp)`**: 목표 속도와 실측 속도의 오차로 가감속 명령을 구한다. 실측 상태 타임스탬프(`stamp`)를 사용해 동일 패킷 중복 처리 시 적분항(`I`)이 폭주하지 않게 막는다.
- **고속 순항 코스팅 (`vehicle_command_bridge.py`)**: 일반 순항 중 목표 속도를 미세하게 초과(`<= 2.4 m/s`)했을 때 물리 브레이크를 밟아 울컥거리는 현상을 없애기 위해 부드러운 타력 주행(`>= -0.22 m/s²`)으로 속도를 맞추고, 정지선·전방 근접 차량 등 실제 감속 상황에서는 최대 제동을 사용한다.
- **`braking_envelope()` 최종 안전 판정**: 현재 속도, 센서 입력 나이, 반응 시간(`reaction_s`), 감속 한계를 바탕으로 필요 제동거리를 계산해 가용 거리보다 크면 브리지 차원에서 제동을 건다. (예: 최근 일반도로 최초 제동 5건 중 1건은 가용 거리 `5.70m`, 요구 거리 `9.58m`에서 작동) [PID](../src/morai_vehicle_interface/morai_vehicle_interface/longitudinal_control.py) · [제동 판정](../src/morai_common/morai_common/safety.py) · [차량 명령 브리지](../src/morai_vehicle_interface/morai_vehicle_interface/vehicle_command_bridge.py)

---

## 5. 고속도로 합류 · 가속차로 선가속과 후방 추격 게이트 (`morai_merge`)

고속도로 합류는 단순히 "옆 칸이 비었는가"가 아니라, **자차가 현재 속도에서 본선 뒷차 속도까지 가속하는 동안 뒷차가 따라잡는 거리**까지 계산한다.

```mermaid
flowchart TD
    A["가속차로 진입<br>(지도에서 합류 구간 자동 감지)"] --> B["후방 115m 차량 탐색<br>motion_corridors() 예측 영역 생성"]
    B --> C{"자차 가속 추격 거리 + 안전거리<br>확보되었는가?<br>& 모서리 예측 겹침 없는가?"}
    C -- "아니오 (빠른 뒷차 접근)" --> D["가속차로에서 먼저 가속하며 대기<br>(속도 고정 금지, 끝단 도달 전 대기)"]
    C -- "예 (0.5초 연속 클리어 확인)" --> E["합류 경로 실행<br>(MERGE_LOCAL -> MERGE_FOLLOW_GLOBAL)"]
    E --> F["본선 차선 안착 후<br>committed_reference 인계 및 순항"]
```

1. **합류 구간 감지**: MGeo 지도에서 두 차로가 만나는 지점과 진행 방향을 비교해 가속차로 합류 구간을 자동 식별한다. [합류 구간 판단](MERGE_ADVISOR.md)
2. **예측 이동 영역(`motion_corridors()`)**: 뒤차가 일정 시간 동안 본선 차로를 따라 진행할 궤적을 차로 폭을 유지한 채 투영한다. (단순 직선 확장 시 곡선에서 옆 차로 점유를 과대평가하는 문제를 방지) [이동 영역 생성](../src/morai_merge/morai_merge/motion_corridors.py)
3. **후방 양보 및 선가속 게이트(`RearCorridorYield.update()`, `check_lane()`)**:
   - 뒤차가 자차 실측 속도보다 빠르면, 자차가 뒷차 속도까지 가속하는 동안 좁혀지는 추격 거리(`d_catchup`)와 안전 차간거리가 확보되기 전까지 차선 변경을 보류하고 가속차로에서 먼저 속도를 올린다.
   - 차체 **모서리만 차선을 넘어가는 상황**에서도 뒤차 예측 궤적과 겹치면 `WAIT_REAR_PREDICTION_OVERLAP`으로 진입을 차단하며, `0.5초` 이상 안전 조건이 유지될 때 진입을 확정한다. [뒤차 양보 판단](../src/morai_merge/morai_merge/rear_yield.py)
4. **합류 완료 인계(`MergeCoordinator.update_committed_reference()`)**: 합류가 끝나면 `completed_reference_merges`로 완료를 마킹해 옆 가속차로 끝단 오인 정지(`WAIT_AT_ACCELERATION_LANE_END`)를 막고 본선 주행으로 자연스럽게 넘긴다. [합류 실행 조정](../src/morai_merge/morai_merge/coordinator.py)

---

## 6. 회전교차로 양보 및 `3.0m` 근접 추종 합류 (`_apply_junction_rear_yield`)

회전교차로에서는 **"정지선 1회 정지 + 회전 차량 양보 + 통과 직후 즉시 합류 추종"** 세 가지가 연속으로 동작한다.

1. **정지선·합류 지점 자동 추출 (`configure_junction_merges`)**:
   - MGeo 링크 연결에서 전역 경로가 회전교차로 원형 링크(`priority_link`)로 합류하는 지점(`merge_station`)과 안전 정지선(`yield_station`), 그리고 자차 정차 시 앞범퍼 위치(`nose_s_rel`)를 계산한다.
2. **정지선 1회 정지 래치 (`_junction_stop_state`)**:
   - 진입 전 정지선 구간(`yield_st - 8.5m <= station <= yield_st + 3.0m`)에서 속도가 `0.45 m/s` 이하로 한 번 정지하면 `done = True`를 50Hz로 래치한다. 이로써 출발 후 다시 정지선을 지나며 두 번 멈추는 현상(이중 정지)을 방지한다.
3. **접근 차량 양보 vs 통과 차량 즉시 추종**:
   - 좌측에서 다가오는 회전 차량이 충돌 구간에 있거나(`in_conflict`), 도달 예상 시간 `t_rear`가 자차 합류 소요 시간 `t_req`보다 짧으면 정지선에서 대기한다.
   - **차량 뒷범퍼가 내 앞범퍼 충돌선(`nose_s + 0.45m`)을 이미 통과(`s_rear > nose_s + 0.45`)한 순간**부터는 앞차가 아직 지역경로(`~30m`) 위에 남아 있더라도 `threats`에서 제외한다.
   - 이후에는 일반 차선 회피와 동일하게 `checked_collision_prefix`(`BRAKING_PREFIX`) + `finite_prefix_speed`가 **범퍼 간격 `3.0m`** 기준으로 속도를 제어하므로, 회전하며 멀어지는 앞차 뒤로 즉시 진입해 따라간다. (LiDAR 후면 클러스터가 쪼개져 순간 속도가 `0`으로 잡혀도 정지하지 않고 부드럽게 접근·유지) [회전교차로 양보 로직](../src/morai_navigation/morai_navigation/local_route_core.py#L195-L330)

---

## 7. 교차로 신호등 FSM (`TrafficLightFSM`)

1. **정지선 매칭**: `TrafficStopMap.route_targets()`가 전역 경로 상의 신호등 정지선 후보를 찾고 `route_progress()`로 남은 거리를 계산한다. [정지선 매칭](../src/morai_navigation/morai_navigation/traffic_stop_map.py)
2. **신호 인식**: 카메라 모드에서는 `YoloTrafficModel.infer()`로 6클래스 신호등을 추론하고, 시뮬레이터 기본 스크립트에서는 설정(`traffic_signal_source`)에 따라 카메라 또는 MORAI UDP 신호를 입력받는다. [영상 추론](../src/morai_traffic_light/morai_traffic_light/model.py) · [입력원 설정](SIMULATOR_SIGNAL_SOURCE.md)
3. **상태 전이 (`TrafficLightFSM.observe()`, `update()`)**:
   - 신호가 불명확하거나 적색이면 정지선 앞에 멈출 수 있는 속도로 감속 접근한다.
   - 카메라 모드에서는 서로 다른 연속 프레임으로 허용 신호(녹색/좌회전)를 확인한 뒤 출발하며, **앞범퍼가 정지선을 지난 뒤에는 교차로 내부에서 인식이 잠깐 끊겨도 급정지하지 않도록 통과(`PASS`) 상태를 유지**한다. [상태 전이 코드](../src/morai_navigation/morai_navigation/traffic_light_fsm.py) · [교차로 동작 명세](TRAFFIC_LIGHT_FSM.md)

---

## 8. 터널 주행 · GPS 음영 대응 차선 중심 추종 (`morai_camera`)

1. **차선 검출 (`lane_core.py`)**: `LaneDetector.color_masks()`가 영상에서 백색/황색 차선 후보를 추출하고, 슬라이딩 윈도우 `search()`, 다항식 피팅 `fit_curve()`, 기하 타당성 검사 `validate_fits()`를 거쳐 `update_center()`로 주행 중심선을 갱신한다. [차선 검출](../src/morai_camera/morai_camera/lane_core.py)
2. **무측위 터널 평가 (`tunnel_core.py`)**: `evaluate()`는 글로벌 GPS/방위를 전혀 읽지 않고 **카메라 차선 기하 + 차량 속도 + LiDAR**만 사용한다. `lane_geometry()`에서 구한 곡률 $\kappa$로 목표 속도를 $\sqrt{1.5 / |\kappa|}$ 이하로 제한하고, 직진 자세와 예상 조향 자세 양쪽에 대해 제동 여유를 검사한다. [터널 판단 함수](../src/morai_camera/morai_camera/tunnel_core.py)
3. **시연 범위**: 기존 `run_tunnel_test.sh`는 카메라 1번 시험 종료 안내용이며, 현재 카메라 5번 차선 중심 시험은 [run_camera5_center_test.sh](../run_camera5_center_test.sh) 진입점을 사용한다.

---

## 9. 고속도로 모드 전환 (`road_speed.py`)

- **카메라 표지판 기반 (`HighwaySignConfirmation`)**: `110` 속도 표지판을 신뢰도 `0.5` 이상, 서로 다른 최신 영상 `3개` 이상, `0.2초` 이상 관측하면 `/behavior/road_speed_mode`를 `HIGHWAY`로 전환한다.
- **MGeo 링크 속성 연동**: 표지판 카메라 패킷이 없더라도 MGeo 링크(`road_type: highway` 또는 `max_speed >= 80`)에 진입하면 자동으로 `HIGHWAY` 모드(`100~110 km/h`, 전방 `450m` 탐색 윈도우, 합류 후 차간거리 `23m`)가 활성화되고, 일반도로 링크(`<= 60 km/h`)로 나오면 자동 복귀한다. [도로 모드 코드](../src/morai_common/morai_common/road_speed.py) · [표지판과 ROS 2 연결](HIGHWAY_SIGN_MODE.md)

---

## 10. 자율 후진주차 · `v1.8 Pure SAC` 강화학습 (`rear_parking`)

기존 경로 계획(`Hybrid A*`, `Reeds-Shepp`)이나 전문가 궤적 모방(Behavioral Cloning `0%`) 없이, **오직 시행착오와 보상 함수만으로 학습한 100% 순수 강화학습(Pure SAC)**으로 직각·사선 후진 주차를 수행한다.

### 10.1 왜 SAC(Soft Actor-Critic) + `[512, 512, 256]`인가?
- **연속 제어와 탐색 균형**: 주차는 전진/후진 속도 요청과 조향각 `[-1, 1]^2`를 연속적으로 조절해야 한다. SAC는 누적 보상뿐 아니라 **행동 엔트로피(탐색 다양성)**까지 함께 최대화하는 Off-Policy 알고리즘이라 리플레이 버퍼(`1.7 GB`)를 재사용하며 좁은 주차 공간의 해법을 안정적으로 찾는다.
- **신경망 용량 검증**: 동일 커리큘럼·동일 `100만` 스텝 조건에서 `[256, 256]` 망(`VT 2/159`) 대비 **`[512, 512, 256]` 망(`VT 21/159`)** 이 압도적으로 빨리 고난도 기동을 학습함이 입증되어 `Model C` 아키텍처로 채택했다.

### 10.2 218차원 관측 공간 (`observation.py`)
정책 신경망이 `0.1초(10Hz)`마다 입력받는 218개 숫자 구성은 다음과 같다([observation.py](../rear_parking/src/parking_v18/perception/observation.py)):
- **목표 주차칸 기하(12차원)**: 차량 기준 목표칸 중심 상대 위치 `(dx, dy)`, 상대 방향 `(sin, cos)`, 주차칸 네 꼭짓점 상대 좌표 `8`개
- **차량 상태 및 기어 FSM(24차원)**: 실측 속도·조향각(`2`), 현재 체결 기어 D/R(`2`), 요청 기어 D/Stop/R(`3`), 기어 FSM 5상태(`5`), 변속 잔여/반대명령/정지누적/성공유지 시간(`4`), 최근 5스텝 정책 행동 이력(`10` 중 일부 및 추적 유효성 `1`)
- **주변 장애물 & 지도 금지 영역 센서(168차원)**: 차량 중심 기준 `48`방향 장애물 거리 레이 + 유효 마스크 + 금지 영역 레이(`48×3 = 144`), 차체 외곽 8방향 장애물/금지 영역 근접 센서(`8×3 = 24`) + 확장 상태(`11`)

### 10.3 보상 설계 (**PBRS**)와 3단계 순수 RL 커리큘럼
실제 `v1.8 Pure SAC (Model C 2.00M / 3.00M)` 학습에는 **이론적으로 최적 정책을 왜곡하지 않는 PBRS(Potential-Based Reward Shaping, `use_pbrs: true`)** 가 핵심 보상 구조로 들어가 있다 ([core_sim.py](../rear_parking/src/parking_v18/envs/core_sim.py#L87-L102), [default.yaml](../rear_parking/saved_releases/v18_pure_sac_net512_3000k_20261215/configs/default.yaml#L92-L106)).

1. **종결 보상 + 시간 페널티 (`r_term + r_time`)**:
   - **성공 (`PARKING_COMPLETED_HOLD`)**: **`+100.0`**
   - **충돌 / 타 주차칸 침범 / 주행 영역 이탈 / 금지 구역 침범**: **`-100.0`** (`false_completion`: `-30.0`)
   - **시간 페널티**: 초당 **`-0.20`** (`0.1초` 스텝당 `-0.02`, 불필요한 지연 방지)
2. **PBRS 상태 퍼텐셜 보상 (`r_shape`)**:
   - 목표 위치 거리 $d$와 목표 각도 오차 $\Delta\theta$로 상태 퍼텐셜 $\Phi(s)$를 정의한다:
     $$\Phi(s) = -\min\!\Big(10.0,\; 0.8\,d + 2.0\,(1 - \cos\Delta\theta)\Big)$$
   - 매 스텝(비종료 시) **$\;F(s, s') = \gamma\,\Phi(s') - \Phi(s)$**, 실제 종료 시 **$\;F_{\text{terminal}} = -\Phi(s)$** 를 더한다.
   - **왜 PBRS를 썼나?**: 단순 거리 보상을 쓰면 목표 근처에서 맴돌며 점수를 빨아먹는(Reward Hacking) 부작용이 생기지만, PBRS는 환경과 SAC 알고리즘이 **동일한 할인율 $\gamma$**를 공유함으로써 **최적 정책의 불변성(Policy Invariance)**을 수학적으로 보장하면서도 희소한 `+100` 성공 지점까지의 학습 속도를 크게 높여준다.
3. **(이전 `parking_rl/` 실험 참고)**: 초기 `parking_rl` 계보에서는 `BayEntryProgress`, `ReverseEntryProgress`([reverse_entry_progress.py](../rear_parking/src/parking_rl/reverse_entry_progress.py))처럼 전진 재정렬 후 후진 진입을 별도 보너스로 주는 실험도 진행했으나, 최종 `v1.8 Pure SAC`에서는 깔끔한 **Euclidean PBRS + 단일 $\gamma$** 체계로 통합해 Critic 불일치 없이 수렴시켰다.
4. **3단계 순수 RL 커리큘럼 (`L1..L5`)**: `0~20만` 쉬운 정렬(`L1/L2`) 부트스트랩 → `20~50만` 중간 난이도(`L1..L4`) → `50만~300만` 직각·90° 통로·극한 자세(`L1..L5`) 전체 투입 + 삐딱한 주변 차량(`0~3대`) 무작위 배치.

### 10.4 MORAI 실시간 실행 구조 (`10Hz` 정책 + `100Hz` 기어 FSM + 안전 모니터)

| 순서 | 함수 | 차량에서 일어나는 일 |
|---|---|---|
| ① 좌표 변환 | `world_to_lot()`, `lot_to_world()` | MORAI 지도 좌표를 주차장 기준 좌표계로 변환해 학습 환경과 1:1 대응시킨다. |
| ② 통로 접근 | `plan_aisle_approach_if_needed()`, `execute_aisle_approach()` | 목표칸에서 `7.2m` 이상 먼 통로에 있으면 먼저 칸 앞 통로까지 이동·정차한 뒤 RL에 인계한다. |
| ③ `10Hz` 정책 추론 | `build_observation()`, `step_policy_10hz()` | 218차원 관측을 생성해 SAC 결정적 정책(`deterministic=True`)으로 `[속도 요청, 조향 요청]`을 출력한다. |
| ④ `100Hz` 기어·안전 제어 | `step_control_100hz()`, `PredictiveSafetyMonitor` | 전진↔후진 전환 시 완전 정지 후 변속(`gear_fsm.py`)을 보장하고, 충돌 직전에는 Zero-GT 안전 모니터가 비상 제동한다. |
| ⑤ 완료 판정 | `execute_pure_sac_parking()` | 목표 위치·각도 오차 이내에서 `0.5s + 0.5s` 정차 유지(`PARKING_COMPLETED_HOLD`) 시 `P` 기어를 체결하고 종료한다. |

### 10.5 학습 마일스톤 및 검증 결과 (`2.00M` → `3.00M` 저학습률 다듬기)

| 평가 지표 | `Model C 2.00M` (`lr=2e-4`) | `Model C 3.00M` (`lr=1e-4 → 5e-5`) | 비고 |
|---|---|---|---|
| **`VT_159` SafetyON (충돌률)** | `146/159` (`91.8%`, 충돌 `0%`) | **`152/159` (`95.6%`, 충돌 `0%`)** | 사선 칸(`angled_01~11`) `100%` |
| **`VT_L34_68` 고난도 원거리 Raw** | `58/68` (`85.3%`) | **`63/68` (`92.6%`)** | 90° 통로(`L3·L4`) 대폭 개선 |
| **약한 칸 전용 평가셋 (`240`개)** | `168/240` (`70.0%`) | **`220/240` (`91.7%`)** | `bay_17·19·20` 집중 개선 |
| **`OOD_158` SafetyON** | `148/158` (`93.7%`) | `148/158` (`93.7%`) | 미학습 배치 일반화 유지 |
| **평균 위치 정밀도** | `6.1 cm` | `8.1 cm` | `3.0M`은 MORAI 실차 재검증 대기 |

- **MORAI 실전 시연 기록**:
  - `2.00M` 모델: 직각 주차칸 `bay_20` **`24.6초`** 완료 (위치 오차 **`8.6 cm`**, 각도 오차 **`0.17°`**, `P` 기어 체결)
  - `3.00M` 모델([v18_pure_sac_net512_3000k_20261215](../rear_parking/saved_releases/v18_pure_sac_net512_3000k_20261215/MANIFEST_README.md)): 사선 주차칸 `angled_03` `70.014초` 정차 완료 (위치 오차 `7.91 cm`, 각도 오차 `0.15°`, 43~62초 구간 변속 9회)
- **관련 파일**: [MORAI 실행 코드](../rear_parking/tools/run_morai_v18_sac.py) · [관측과 주기별 제어](../rear_parking/src/parking_v18/morai/operational_adapter.py) · [행동 해석과 변속](../rear_parking/src/parking_v18/controllers/gear_fsm.py) · [개발 과정과 실험 기록](MORAI_DEVELOPMENT_HISTORY_KO.html)
