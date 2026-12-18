#!/usr/bin/env bash
set -euo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 - "$workspace" <<'PY'
import fcntl,json,psutil,signal,sys,time
from pathlib import Path
root=Path(sys.argv[1]);record=root/'.lidar_labeler.pid'
if not record.exists():print('실행 중인 3D 라벨러가 없습니다.');raise SystemExit(0)
job=json.loads(record.read_text())
try:
    process=psutil.Process(job['pid'])
    if process.create_time()!=job['created_at'] or str(root/'experiments/lidar_3d_labeler/app.py') not in process.cmdline():
        raise SystemExit('기록된 PID가 다른 프로그램이므로 종료하지 않았습니다.')
    process.send_signal(signal.SIGINT)
except psutil.NoSuchProcess:pass
with (root/'.lidar_labeler.lock').open('a') as lock:
    deadline=time.monotonic()+10
    while True:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:
            if time.monotonic()>deadline:raise SystemExit('종료 대기 시간 초과. 라벨러 창을 확인하세요.')
            time.sleep(.1)
print('3D 라벨러를 저장하고 종료했습니다. 주행·인지 스택은 유지했습니다.')
PY
