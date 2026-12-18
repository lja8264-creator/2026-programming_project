#!/usr/bin/env bash
set -euo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
launcher_data="${MORAI_LAUNCHER_DATA:-$HOME/Applications/MORAI/MoraiLauncher_Lin/MoraiLauncher_Lin_Data}"
exec python3 "$workspace/external/MORAI_ParkingSign_Linux_26.R1.H3/install.py" "$launcher_data" "$@"
