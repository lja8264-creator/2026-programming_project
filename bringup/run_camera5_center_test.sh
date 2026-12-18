#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
/usr/bin/python3 "$workspace/tools/recording_cpu_budget.py" start || true
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"
export FASTRTPS_DEFAULT_PROFILES_FILE="$workspace/config/fastdds_local.xml"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset ROS_STATIC_PEERS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /usr/bin/python3 "$workspace/experiments/camera1_center_follow/runner.py" --camera-id 5 "$@"
