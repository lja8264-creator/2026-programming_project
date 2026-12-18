#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Compatibility entry point: the user's current default is 30km/h.
exec "$workspace/run_drive30.sh" "$@"
