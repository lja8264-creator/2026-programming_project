#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -eq 0 && "${MORAI_PREVIEW_ONLY:-0}" != 1 ]]; then
  exec "$workspace/run_lattice_follow.sh"
fi
exec 8>"$workspace/.navigation.lock"
if ! flock -w 5 8; then
  echo '기존 지도 세션을 stop_map_obstacles.sh로 종료하세요.' >&2
  exit 1
fi
# Take over the complete read-only pipeline before owning its LiDAR lock.
/usr/bin/python3 "$workspace/tools/parking_input_handoff.py"
exec 9>"$workspace/.lidar.lock"
if ! flock -w 5 9; then
  echo '기존 라이다 세션을 stop_lidar.sh로 종료하세요.' >&2
  exit 1
fi
# Point clouds exceed the default 512KiB Fast DDS shared-memory segment.
if [[ "${MORAI_DISCOVERY_RANGE:-LOCALHOST}" == LOCALHOST ]]; then
  default_dds_profile="$workspace/config/fastdds_loopback.xml"
else
  default_dds_profile="$workspace/config/fastdds_local.xml"
fi
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$default_dds_profile}"
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"
lidar_vendor="$workspace/vendor/velodyne/root/opt/ros/jazzy"
export AMENT_PREFIX_PATH="$lidar_vendor:${AMENT_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="$lidar_vendor/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$lidar_vendor/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
# MORAI uses local UDP here. Do not mix same-domain nodes from other PCs.
# Explicit distributed operation can opt in with MORAI_DISCOVERY_RANGE=SUBNET.
export ROS_AUTOMATIC_DISCOVERY_RANGE="${MORAI_DISCOVERY_RANGE:-LOCALHOST}"
if [[ "$ROS_AUTOMATIC_DISCOVERY_RANGE" == LOCALHOST ]]; then
  unset ROS_STATIC_PEERS
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}"
/usr/bin/python3 "$workspace/tools/navigation_process_guard.py"
printf '%s\n' "$$" > "$workspace/.map_obstacles.pid"
# Persist the requested default even when an old command passes 3km/h.
launch_args=("$@")
fixed_mode=true
follow_mode=false
for arg in "${launch_args[@]}"; do
  case "$arg" in fixed_speed:=false|fixed_speed:=False|fixed_speed:=0) fixed_mode=false;; esac
  case "$arg" in follow_lattice_route:=true|follow_lattice_route:=True|follow_lattice_route:=1) follow_mode=true;; esac
done
if [[ "$fixed_mode" == true && "$follow_mode" == false ]]; then
  normalized=()
  for arg in "${launch_args[@]}"; do
    case "$arg" in max_speed_kmh:=*|fixed_speed:=*) ;; *) normalized+=("$arg");; esac
  done
  launch_args=("${normalized[@]}" max_speed_kmh:=30.0 fixed_speed:=true)
fi
/usr/bin/python3 "$workspace/tools/parking_pose_owner.py" --handoff
exec ros2 launch morai_bringup map_obstacles.launch.py "${launch_args[@]}"
