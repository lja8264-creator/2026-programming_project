#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$workspace/config/fastdds_loopback.xml}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export YOLO_CONFIG_DIR="$workspace/.cache/ultralytics"
python_bin="$workspace/.venv-traffic/bin/python"
if [[ ! -x "$python_bin" ]]; then
  echo '.venv-traffic Python 환경이 없습니다.' >&2
  exit 1
fi
if [[ " $* " != *" --check "* ]]; then
  /usr/bin/python3 "$workspace/tools/recording_cpu_budget.py" start || true
fi
exec "$python_bin" "$workspace/external/MORAI_LABELING_FINAL/LABELING_FINAL.py" "$@"
