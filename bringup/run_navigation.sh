#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec 9>"$workspace/.navigation.lock"
if ! flock -n 9; then
  echo 'Navigation is already running. Use ./stop_navigation.sh first.' >&2
  exit 1
fi
python3 - "$workspace/.navigation.pid" <<'CHECK'
from pathlib import Path
import sys
record=Path(sys.argv[1])
if record.exists():
    try:
        raw=Path('/proc/'+record.read_text().strip()+'/cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:
        raw=[]
    if b'morai_bringup' in raw and b'navigation.launch.py' in raw:
        raise SystemExit('Navigation is already running. Use ./stop_navigation.sh first.')
CHECK
# Point clouds exceed the default 512KiB Fast DDS shared-memory segment.
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$workspace/config/fastdds_local.xml}"
source /opt/ros/jazzy/setup.bash
if [[ ! -f "$workspace/install/morai_bringup/share/morai_bringup/package.xml" ]]; then
  echo '먼저 ~/morai_ws에서 colcon build --packages-up-to morai_bringup을 실행하세요.' >&2
  exit 1
fi
source "$workspace/install/setup.bash"
# MORAI uses local UDP here. Do not mix same-domain nodes from other PCs.
# Explicit distributed operation can opt in with MORAI_DISCOVERY_RANGE=SUBNET.
export ROS_AUTOMATIC_DISCOVERY_RANGE="${MORAI_DISCOVERY_RANGE:-LOCALHOST}"
if [[ "$ROS_AUTOMATIC_DISCOVERY_RANGE" == LOCALHOST ]]; then
  unset ROS_STATIC_PEERS
fi
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}"
printf '%s\n' "$$" > "$workspace/.navigation.pid"
/usr/bin/python3 "$workspace/tools/parking_pose_owner.py" --handoff
exec ros2 launch morai_bringup navigation.launch.py "$@"
