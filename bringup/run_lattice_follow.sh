#!/usr/bin/env bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export MORAI_SIM_TUNNEL_ZONE="$workspace/src/morai_bringup/config/gnss_denied_zones.json"
# Keep desktop software recording from occupying every CPU during this session.
/usr/bin/python3 "$workspace/tools/recording_cpu_budget.py" start || true
# The supported simulator's five sensor spin threads otherwise consume five
# logical CPUs continuously. The helper verifies the signature and saves undo.
if ! python3 "$workspace/tools/morai_sensor_cpu.py" --apply; then
  printf '%s\n' 'MORAI CPU 배치 조정에 실패했습니다. 기본 배치로 주행 스택을 실행합니다. 지연을 다시 확인하세요.' >&2
fi
# MORAI VLP16 sends 75 packets together (0..359.6 degrees), while the
# hardware driver's RPM estimate requests 76. End at the final packet's
# first-block angle (355.2 degrees), before waiting for the next burst.
# The complete-frame receiver is used here. The cut angle also fixes the
# native-driver fallback (morai_lidar_bursts:=false). Generic defaults stay native.
# Mount translation matches parking_sensor_low_latency.json loaded in MORAI.
exec "$workspace/run_map_obstacles.sh" morai_lidar_bursts:=true lidar_cut_angle:=6.19591884457987 lidar_sensor_x:=1.07 lidar_sensor_y:=-0.01 lidar_sensor_z:=1.33 auto_safety_recovery:=true obstacle_age_stop_enabled:=false merge_enabled:=true merge_simulator_objects:=true speed_sign_highway_enabled:=true emergency_braking_enabled:=true safety_latch_enabled:=false traffic_light_fsm:=true traffic_signal_source:=camera simulator_three_lamp_left_on_green:=false append_goals:=false auto_start:=true gnss_localization:=true "$@" max_speed_kmh:=60.0 lidar_x_max:=90.0 minimum_horizon_m:=45.0 maximum_horizon_m:=150.0 horizon_time_s:=8.0 inspection_only:=false follow_lattice_route:=true lattice_enabled:=true fixed_speed:=true drive_enabled:=true
