#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
drive=false
case "${1:-}" in --drive) drive=true; shift;; --preview|'') [[ $# == 0 ]] || shift;; *) echo 'Usage: ./run_auto_parking.sh [--preview|--drive]'; exit 2;; esac
[[ $# == 0 ]] || { echo 'Usage: ./run_auto_parking.sh [--preview|--drive]'; exit 2; }
exec 7>"$workspace/.auto_parking.lock"
flock -n 7 || { echo 'Auto parking is already running.'; exit 1; }
# A separately running road bridge may send directly to MORAI. Use a single
# guarded-road -> loopback proxy -> final sender chain for this launch.
if ! flock -n "$workspace/.navigation.lock" true; then
  echo '다른 주행 세션이 실행 중입니다. stop_map_obstacles.sh로 종료한 뒤 run_auto_parking.sh를 실행하세요.'; exit 1
fi
export FASTRTPS_DEFAULT_PROFILES_FILE="$workspace/config/fastdds_local.xml"
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if ! python3 "$workspace/tools/morai_sensor_cpu.py" --apply; then
  echo "MORAI 센서 CPU 배치 조정을 적용하지 못했습니다. 기본 배치로 실행합니다." >&2
fi
mission_args=()
[[ "$drive" == false ]] || mission_args+=(--drive)
exec /usr/bin/python3 "$workspace/tools/run_auto_parking.py" "${mission_args[@]}"
