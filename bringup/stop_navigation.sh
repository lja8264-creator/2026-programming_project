#!/usr/bin/env bash
set -euo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 - "$workspace/.navigation.pid" <<'PY'
from pathlib import Path
import os,signal,sys
record=Path(sys.argv[1])
if not record.exists():raise SystemExit('No navigation session started by run_navigation.sh was recorded.')
pid=int(record.read_text().strip())
try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
except FileNotFoundError:raise SystemExit('Navigation is already stopped.')
if b'morai_bringup' not in cmd or b'navigation.launch.py' not in cmd:
    raise SystemExit('Recorded PID is no longer the navigation launch. Nothing was stopped.')
os.kill(pid,signal.SIGINT)
print('Stopping navigation. Source and map files are preserved.')
PY
