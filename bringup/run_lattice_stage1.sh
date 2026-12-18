#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Last arguments deliberately enforce stage 1 even if an old drive flag is supplied.
exec "$workspace/run_map_obstacles.sh" "$@" inspection_only:=true drive_enabled:=false auto_start:=false
