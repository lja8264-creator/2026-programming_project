#!/usr/bin/env bash
set -euo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 - "$workspace/.lidar.pid" <<'PY'
from pathlib import Path
import os,signal,sys
record=Path(sys.argv[1])
if not record.exists():raise SystemExit('No LiDAR launcher record.')
pid=int(record.read_text().strip())
try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
except FileNotFoundError:raise SystemExit('LiDAR session already stopped.')
if b'morai_lidar_perception' not in cmd or b'lidar.launch.py' not in cmd:
    raise SystemExit('PID no longer matches; no process stopped.')
os.kill(pid,signal.SIGINT)
print('Stopping LiDAR session. Source files are preserved.')
PY
