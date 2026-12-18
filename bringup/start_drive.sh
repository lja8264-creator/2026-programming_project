#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$workspace/config/fastdds_loopback.xml}"
export ROS_AUTOMATIC_DISCOVERY_RANGE="${MORAI_DISCOVERY_RANGE:-LOCALHOST}"
unset ROS_STATIC_PEERS
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}"
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"

if ! pgrep -f "morai_navigation/lib/morai_navigation/path_tracker" >/dev/null 2>&1; then
  echo "오류: 현재 주행 제어 노드(path_tracker)가 꺼져 있습니다!" >&2
  echo "미리보기 전용(./run_map_obstacles.sh)이 아니라 반드시 아래 명령으로 RViz를 켜야 주행이 됩니다:" >&2
  echo "  ./stop_map_obstacles.sh && ./run_lattice_follow.sh lidar_sensor_x:=1.07 lidar_sensor_y:=-0.01 lidar_sensor_z:=1.33 append_goals:=false" >&2
  exit 1
fi

action="${1:-start}"
case "$action" in
  start)  service="/mgeo/start" ;;
  stop)   service="/mgeo/stop" ;;
  clear)  service="/mgeo/clear_route" ;;
  status) service="/mgeo/status" ;;
  *)
    echo "사용법: ./start_drive.sh [start|stop|clear|status]" >&2
    exit 1
    ;;
esac

exec ros2 service call "$service" std_srvs/srv/Trigger "{}"
