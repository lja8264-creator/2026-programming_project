#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "$workspace/run_map_obstacles.sh" drive_enabled:=true auto_start:=true max_speed_kmh:=30.0 fixed_speed:=true "$@"
