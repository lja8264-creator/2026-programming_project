#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
/usr/bin/python3 "$workspace/tools/recording_cpu_budget.py" start || true
camera_id=5
for arg in "$@"; do
  case "$arg" in camera_id:=*) camera_id="${arg#camera_id:=}" ;; esac
done
if [[ "$camera_id" != 5 ]]; then
  echo "1번 카메라 차선 인식은 제거됐습니다. camera_id:=5를 사용하세요." >&2
  exit 1
fi
exec 7>"$workspace/.lane_camera${camera_id}.lock"
if ! flock -n 7; then
  echo "기존 Camera-$camera_id 차선 창을 Q로 종료하세요." >&2
  exit 1
fi
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"
export FASTRTPS_DEFAULT_PROFILES_FILE="$workspace/config/fastdds_local.xml"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset ROS_STATIC_PEERS
camera_port=9202
shared_tap=false
if [[ "$camera_id" == 5 ]]; then
  /usr/bin/python3 "$workspace/experiments/camera1_center_follow/camera5_share.py" ensure
  shared_tap=$(/usr/bin/python3 - "$workspace" <<'CHECK'
import sys
sys.path.insert(0,sys.argv[1]+'/experiments/camera1_center_follow')
from camera5_share import shared_running
print('true'if shared_running(9213)else 'false')
CHECK
)
  if [[ "$shared_tap" == true ]]; then camera_port=9213; else camera_port=9202; fi
fi
start_camera=$(python3 - "$camera_port" <<'PY'
import errno,socket,sys
with socket.socket(socket.AF_INET,socket.SOCK_DGRAM)as probe:
    try:probe.bind(('0.0.0.0',int(sys.argv[1])))
    except OSError as error:
        if error.errno!=errno.EADDRINUSE:raise
        print('false')
    else:print('true')
PY
)
printf '%s\n' "Camera-$camera_id 원거리: 전방 20m / 폭 8m. far_m:=15.0 / width_m:=10.0 변경 가능. Q 종료 / ROI S 저장."
exec ros2 launch "$workspace/experiments/camera1_center_follow/far_camera.launch.py" "camera_id:=$camera_id" "camera_port:=$camera_port" "shared_tap:=$shared_tap" "start_camera:=$start_camera" "$@"
