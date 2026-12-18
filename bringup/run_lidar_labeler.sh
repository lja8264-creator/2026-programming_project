#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec 9>"$workspace/.lidar_labeler.lock"
if ! flock -n 9; then
  printf '%s\n' '3D 라벨러가 이미 실행 중입니다. 기존 창 또는 ./stop_lidar_labeler.sh를 사용하세요.' >&2
  exit 1
fi
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset ROS_STATIC_PEERS
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$workspace/config/fastdds_loopback.xml}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${QT_QPA_PLATFORM_PLUGIN_PATH:-}" == *cv2* ]]; then
  unset QT_QPA_PLATFORM_PLUGIN_PATH QT_QPA_FONTDIR
fi
exec /usr/bin/python3 "$workspace/experiments/lidar_3d_labeler/app.py" "$@"
