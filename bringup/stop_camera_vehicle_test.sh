#!/usr/bin/env bash
set -euo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 - "$workspace" <<'PY'
from pathlib import Path
import json, psutil, signal, sys, time, fcntl
root=Path(sys.argv[1]);record=root/'.camera_vehicle_test.pid'
if not record.exists():
    print('차량 검출 테스트가 실행 중이 아닙니다.');raise SystemExit(0)
job=json.loads(record.read_text())
try:
    process=psutil.Process(job['pid'])
    if process.create_time()!=job['created_at'] or str(root/'experiments/camera_vehicle_detection/runner.py') not in process.cmdline():
        raise SystemExit('다른 프로세스가 기록되어 있어 종료하지 않았습니다.')
    process.send_signal(signal.SIGINT)
except psutil.NoSuchProcess:pass
with (root/'.camera_vehicle_test.lock').open('a') as lock:
    end=time.monotonic()+15
    while True:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:
            if time.monotonic()>end:raise SystemExit('차량 검출 테스트 종료 대기 시간 초과')
            time.sleep(.1)
if record.exists() and json.loads(record.read_text())==job:record.unlink()
print('차량 검출 테스트를 종료했습니다. 기존 주행 스택은 유지했습니다.')
PY
