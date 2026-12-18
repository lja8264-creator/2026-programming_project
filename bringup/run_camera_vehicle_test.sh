#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec 9>"$workspace/.camera_vehicle_test.lock"
if ! flock -n 9; then
  printf '%s\n' '차량 검출 테스트가 이미 실행 중입니다. ./stop_camera_vehicle_test.sh로 종료하세요.' >&2
  exit 1
fi
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset ROS_STATIC_PEERS
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$workspace/config/fastdds_loopback.xml}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export YOLO_CONFIG_DIR="$workspace/.cache/ultralytics"
if [[ ! -f "$workspace/experiments/camera_vehicle_detection/models/yolo11n.pt" ]]; then
  printf '%s\n' '차량 검출 모델 파일이 없습니다. experiments/camera_vehicle_detection/README.md를 확인하세요.' >&2
  exit 1
fi
exec /usr/bin/python3 "$workspace/experiments/camera_vehicle_detection/runner.py" "$@"
