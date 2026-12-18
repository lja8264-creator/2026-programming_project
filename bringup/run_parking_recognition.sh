#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec 9>"$workspace/.parking_recognition.lock"
flock -n 9 || { echo 'Parking recognition is already running.'; exit 1; }
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-$workspace/config/fastdds_local.xml}"
source /opt/ros/jazzy/setup.bash
source "$workspace/install/setup.bash"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-13}"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sensor_file="${PARKING_SENSOR_FILE:-$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sensor_file"])' "$workspace/config/auto_parking.json")}"
[[ -f "$sensor_file" ]] || { echo "Sensor file not found: $sensor_file (set PARKING_SENSOR_FILE)"; exit 1; }
# Reuse a running viewer, or own a headless receiver for this session only.
camera_pid=''
recognition_pid=''
pose_pid=''
cleanup() {
    trap - EXIT INT TERM
    [[ -z "$recognition_pid" ]] || kill -INT "$recognition_pid" 2>/dev/null || true
    [[ -z "$camera_pid" ]] || kill -INT "$camera_pid" 2>/dev/null || true
    [[ -z "$pose_pid" ]] || /usr/bin/python3 "$workspace/tools/parking_pose_owner.py" --handoff --only-pid "$pose_pid"
    [[ -z "$recognition_pid" ]] || wait "$recognition_pid" 2>/dev/null || true
    [[ -z "$camera_pid" ]] || wait "$camera_pid" 2>/dev/null || true
    [[ -z "$pose_pid" ]] || wait "$pose_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if flock -n "$workspace/.parking_camera.lock" true; then
    read -r -a excluded_ids <<< "$(/usr/bin/python3 -c 'import json,sys; print(*json.load(open(sys.argv[1])).get("parking_excluded_camera_ids",[5]))' "$workspace/config/auto_parking.json")"
    camera_args=(--headless)
    [[ "${#excluded_ids[@]}" == 0 ]] || camera_args+=(--exclude-camera-id "${excluded_ids[@]}")
    "$workspace/run_parking_camera.sh" "${camera_args[@]}" 9>&- &
    camera_pid=$!
fi
pose_port_free() {
    /usr/bin/python3 - <<'PY'
import socket
s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
try:s.bind(('0.0.0.0',9094))
except OSError:raise SystemExit(1)
finally:s.close()
PY
}
start_pose_receiver() {
    /usr/bin/python3 -m morai_vehicle_interface.vehicle_state_publisher --ros-args -p frame_id:=mgeo_local -p receive_period_s:=0.005 9>&- &
    pose_pid=$!
    /usr/bin/python3 "$workspace/tools/parking_pose_owner.py" --register "$pose_pid" --owner "$$"
}
if [[ "${PARKING_POSE_RECEIVER:-auto}" != external ]] && pose_port_free; then
    start_pose_receiver
fi
recognition_python=/usr/bin/python3
recognition_args=()
read -r -a reference_plane <<< "$(/usr/bin/python3 -c 'import json,sys; print(*json.load(open(sys.argv[1])).get("camera_reference_ground_plane",[0.,0.,0.]))' "$workspace/config/auto_parking.json")"
recognition_args+=(--ground-plane "${reference_plane[@]}" --pose-fusion)
if [[ -x "$workspace/.venv-traffic/bin/python" && -f "$workspace/training/yolo11n.pt" ]]; then
    recognition_python="$workspace/.venv-traffic/bin/python"
    recognition_args+=(--vehicle-weights "$workspace/training/yolo11n.pt")
fi
"$recognition_python" -m morai_camera.parking_detector --sensor-file "$sensor_file" "${recognition_args[@]}" "$@" &
recognition_pid=$!
pose_restart_after=0
while kill -0 "$recognition_pid" 2>/dev/null; do
    if [[ -n "$pose_pid" ]] && ! kill -0 "$pose_pid" 2>/dev/null && (( SECONDS >= pose_restart_after )); then
        # A navigation handoff removes this record. Never reclaim its port.
        if /usr/bin/python3 "$workspace/tools/parking_pose_owner.py" --check-record "$pose_pid" --owner "$$" && pose_port_free; then
            wait "$pose_pid" 2>/dev/null || true
            start_pose_receiver
            pose_restart_after=$((SECONDS + 2))
        fi
    fi
    sleep .2
done
wait "$recognition_pid"
