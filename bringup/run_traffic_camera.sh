#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$workspace/config/fastdds_local.xml}"
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export YOLO_CONFIG_DIR="$workspace/.cache/ultralytics"
weights="$workspace/models/traffic_6class/best.pt"
inference_python="$workspace/.venv-traffic/bin/python"
if [[ ! -f "$weights" || ! -x "$inference_python" ]]; then
  echo '학습 모델 또는 .venv-traffic 환경이 없습니다. docs/TRAFFIC_6CLASS_CAMERA.md를 확인하세요.' >&2
  exit 1
fi
exec 7>"$workspace/.traffic_camera.lock"
if ! flock -n 7; then
  echo '신호등 노드가 이미 실행 중입니다. 기존 터미널에서 Ctrl+C로 종료한 뒤 실행하세요.' >&2
  exit 1
fi
# Keep earlier '-p confidence:=...' usage while accepting normal launch args.
launch_args=()
while (($#)); do
  case "$1" in
    --ros-args) shift ;;
    -p|--param) launch_args+=("$2"); shift 2 ;;
    *) launch_args+=("$1"); shift ;;
  esac
done
camera_port=9092
for arg in "${launch_args[@]}"; do
  case "$arg" in camera_port:=*) camera_port="${arg#camera_port:=}" ;; esac
done
start_camera=$(python3 - "$camera_port" <<'PY'
import errno,socket,sys
port=int(sys.argv[1])
if not 1<=port<=65535 or port in (9093,9094):
    raise SystemExit('카메라 전용 포트를 지정하세요. 차량 포트 9093/9094는 사용할 수 없습니다.')
with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
    try:probe.bind(('0.0.0.0',port))
    except OSError as error:
        if error.errno!=errno.EADDRINUSE:raise
        print('false')
    else:print('true')
PY
)
if [[ "$start_camera" == false ]]; then
  echo "UDP $camera_port 포트가 사용 중이므로 수신기를 추가하지 않고 기존 /camera/image_raw 토픽을 기다립니다."
fi
exec ros2 launch morai_traffic_light traffic_lights.launch.py \
  "weights:=$weights" "inference_python:=$inference_python" \
  "start_camera:=$start_camera" "${launch_args[@]}"
