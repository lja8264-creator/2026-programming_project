# `morai_ws` 코드 파일 분류 및 역할·시나리오 분배 (`2026-programming_project`)

현재 `morai_ws`에 구현된 실제 파일들을 **인지(정승원) · 판단(이도겸) · 제어(김형준)** 3개 파트로 분류하고, 각 파트별 **3개 세부 시나리오(총 9개)**에 대응시킨 문서입니다.

---

## 1. 정승원 — 인지 (`Perception & Localization`)

### 담당 시나리오 (3개)
1. **LiDAR 3D 점군 처리 및 동적 객체 추적**
2. **카메라 기반 신호등(6클래스)·표지판(`speed_110`, `parking`) 인식 및 주차 UI (`parking_gui.py`)**
3. **터널 GPS 음영 대응 측위(GNSS+IMU/DR) 및 터널 BEV 차선 인식**

### 분류 대상 파일 (`morai_ws` 기준)
- **`src/morai_lidar_perception/`** (전체)
  - `morai_lidar_perception/morai_burst_receiver.py`, `morai_burst.py` (UDP 버스트 수신)
  - `morai_lidar_perception/lidar_obstacle_detector.py`, `detection_core.py`, `box_fitting.py`, `motion_compensation.py` (지면 제거·클러스터링·박스 피팅)
  - `morai_lidar_perception/obstacle_tracking.py`, `heading_confidence.py`, `canonical_occupancy.py`, `road_mask.py` (객체 추적 및 점유 생성)
  - `morai_lidar_perception/map_obstacle_view.py`, `obstacle_display.py` (RViz 시각화)
  - `config/lidar.yaml`, `launch/lidar.launch.py`
- **`src/morai_vehicle_interface/morai_vehicle_interface/` & `src/vehicle_state_interface_msgs/`** (측위/상태 수신 및 메시지)
  - `gnss_localizer.py` (GNSS+IMU 퓨전, 터널 음영 구간 Dead Reckoning 및 출구 재고정)
  - `vehicle_state_publisher.py`, `vehicle_state_subscriber.py`, `vehicle_state_node.py`
  - `vehicle_state_interface_msgs/` (ROS 2 상태/명령 메시지 정의)
- **`src/morai_camera/morai_camera/`** (카메라 검출/측위 파트)
  - `camera_receiver.py`, `traffic_detector.py`, `traffic_overlay.py`
  - `lane_core.py`, `lane_detector.py`, `lane_projection.py`, `lane_roi.py`
  - `parking_detector.py`, `parking_bays.py`, `parking_grid.py`, `parking_tracking.py`, `parking_temporal.py`, `parking_pose_fusion.py`
  - `tunnel_core.py`, `tunnel_trial.py`
- **`experiments/camera1_center_follow/`** (터널 BEV 차선 인식 파트)
  - `camera5_receiver.py`, `camera5_share.py`, `camera5_node.py`, `camera5_detector.py`, `camera5_projection.py`
  - `bev_display.py`, `far_detector.py`, `far_node.py`, `lane_metrics.py`, `far_camera.launch.py`
- **`external/MORAI_LABELING_FINAL/` & `src/morai_traffic_light/`**
  - `LABELING_FINAL.py` (YOLO 신호등·표지판 인식) 및 `morai_traffic_light/`
- **`rear_parking/tools/` (주차 UI 파트 → `perception/parking_ui/`)**
  - `parking_gui.py`, `lot_lap.py`, `lap_path_user.json`

---

## 2. 이도겸 — 판단 (`Decision & Planning`)

### 담당 시나리오 (3개)
1. **MGeo 전역 경로 및 Lattice 지역 회피 경로 계획**
2. **고속도로 합류·톨게이트·회전교차로 양보 판단**
3. **교차로 신호등 FSM 및 주차 미션 전환**

### 분류 대상 파일 (`morai_ws` 기준)
- **`src/morai_navigation/morai_navigation/`** (경로 계획·지역 회피·신호등 FSM 파트)
  - 전역 경로/지도: `global_planner.py`, `map_publisher.py`, `route_regularization.py`, `tight_bend_widening.py`, `route_rviz.py`, `maps/katri/`
  - Lattice 회피/실행 검증: `lattice_route_planner.py`, `lattice_planner.py`, `lattice_inspector.py`, `lattice_inspection.py`, `lattice_core.py`, `lattice_geometry.py`, `lattice_road.py`, `local_path_executor.py`, `local_route_core.py`
  - 회피/복귀/충돌 판정 보조: `avoidance_lane.py`, `candidate_collision.py`, `candidate_display.py`, `candidate_handoff.py`, `checked_collision_prefix.py`, `committed_reference.py`, `distance_candidate_selection.py`, `execution_obstacle_bridge.py`, `fast_hull.py`, `global_curve_seed.py`, `inspection_road.py`, `lane_behavior.py`, `lane_change_transition.py`, `maneuver_connector.py`, `narrow_global.py`, `offroad_comfort_filter.py`, `plan_contract.py`, `planner_core.py`, `planning_occupancy.py`, `return_confirmation.py`, `road_corridor.py`, `road_geometry.py`, `scan_motion.py`, `scan_obstacle_buffer.py`, `smooth_return.py`, `turn_connector.py`, `turn_fit_job.py`, `world_rejoin.py`
  - 신호등 FSM: `traffic_light_fsm.py`, `traffic_light_fsm_node.py`, `traffic_signal_projection.py`, `traffic_stop_map.py`, `simulator_signal.py`, `traffic_constraint.py`
- **`src/morai_merge/`** (전체 — 고속도로 합류·회전교차로 양보·사고 회피)
  - `morai_merge/coordinator.py`, `node.py`, `executor.py`, `road_speed_node.py`
  - `morai_merge/gap.py`, `rear_yield.py`, `merge_follow.py`, `merge_motion.py`, `map_sections.py`, `coverage.py`, `ray_coverage.py`, `simulator_objects.py`, `motion_corridors.py`, `stopped_lead.py`
  - `morai_merge/connector.py`, `geometry.py`, `reference_update.py`, `avoidance_reference.py`, `obstacle_end_reference.py`, `accident_entry.py`, `accident_lane.py`, `rolling_wait.py`, `longitudinal_plan.py`
  - `morai_merge/execution_bundle.py`, `execution_context.py`, `execution_fusion.py`, `execution_prefix.py`, `live_sources.py`, `candidate_display.py`, `audit_map.py`, `sim_curve_replay.py`
  - `config/merge_advisor.yaml`, `launch/merge_advisor.launch.py`
- **`src/morai_camera/morai_camera/`** (주차 미션 계획 파트)
  - `parking_mission_node.py`, `parking_mission_core.py`, `parking_planner.py`, `parking_selection.py`, `parking_search.py`, `parking_corridor.py`, `parking_entry.py`, `parking_rejoin.py`, `parking_trajectory.py`, `parking_core.py`, `parking_transport.py`
- **`rear_parking/tools/`** (주차 미션 전환)
  - `parking_supervisor.py`

---

## 3. 김형준 — 제어 (`Control, Safety & Parking RL`)

### 담당 시나리오 (3개)
1. **횡방향 추종 제어 (Pure Pursuit + 곡률 프리뷰)**
2. **종방향 PID 제어, 독립 안전 제동 및 터널 제어권 믹싱**
3. **자율 후진주차 강화학습 제어 (`v1.8 Pure SAC`)**

### 분류 대상 파일 (`morai_ws` 기준)
- **`src/morai_navigation/morai_navigation/`** (추종·속도 제어 파트)
  - 횡방향 추종: `path_tracker.py`, `follower_core.py`, `pursuit_geometry.py`
  - 커브/속도 프로파일/홀드: `corner_speed_hold.py`, `curve_speed_preview.py`, `guard_speed_preview.py`, `moving_guard_profile.py`, `nominal_speed_governor.py`, `speed_limit_hold.py`, `speed_profile.py`, `data_hold.py`, `decision_diagnostics.py`, `latest_inputs.py`, `stop_snapshot.py`, `telemetry_motion.py`, `common.py`
- **`src/morai_vehicle_interface/morai_vehicle_interface/`** (차량 구동·종방향 제어)
  - `vehicle_command_bridge.py`, `longitudinal_control.py`
- **`src/morai_common/morai_common/`** (안전 제동·충돌 통로·공통 제어 유틸)
  - `safety.py`, `collision.py`, `continuous_collision.py`, `body_clearance.py`, `executor.py`, `obstacle_age.py`, `occupancy.py`, `road_speed.py`, `sim_tunnel.py`, `steering_alignment.py`, `toll_zone.py`, `traffic_constraint.py`, `marker_updates.py`, `udp_timing.py`
- **`experiments/camera1_center_follow/`** (터널 제어권 믹싱·차선 추종 제어 파트)
  - `tunnel_lane_mux.py`, `core.py`, `app.py`, `runner.py`, `stability.py`
- **`rear_parking/`** (`v1.8 Pure SAC` 후진주차 학습 및 실시간 제어)
  - `src/parking_rl/` 전체 (`reverse_entry_progress.py` 등 관측·PBRS 보상·SAC 정책·환경)
  - `tools/run_morai_v18_sac.py` 및 학습/평가 보조 스크립트 전체(`parking_rl/tools/`)
- **`tools/` (`control/tools/`)**
  - `recording_cpu_budget.py` 등 실행 보조 유틸

---

## 4. 공용 브링업 및 실행 설정 (3인 공통)
- **`src/morai_bringup/`**: `launch/map_obstacles.launch.py`, `launch/navigation.launch.py`, `config/lattice_follow.yaml`, `config/lattice_stage1.yaml`, `config/traffic_fsm.yaml`, `config/vehicle.yaml`, `config/gnss_denied_zones.json`, `rviz/*.rviz`
- **루트 실행 스크립트**: `run_lattice_follow.sh`, `run_map_obstacles.sh`, `stop_map_obstacles.sh`, `run_labeling_final.sh`
- **문서**: `docs/ALGORITHMS_KO.md`, `docs/ROLE_DISTRIBUTION_KO.md`
