#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export FASTRTPS_DEFAULT_PROFILES_FILE="$workspace/config/fastdds_local.xml"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python3 "$workspace/experiments/camera1_center_follow/lane_metrics.py" "$@"
