#!/usr/bin/env bash
set -euo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 - "$workspace/.camera1_center_test.pid" <<'PY'
import fcntl,json,os,signal,sys,time
from pathlib import Path
record=Path(sys.argv[1])
if not record.exists():
    print('실행 중인 카메라 중앙선 테스트가 없습니다.');raise SystemExit(0)
data=json.loads(record.read_text());pid=data['pid'];proc=Path(f'/proc/{pid}')
try:
    cmd=(proc/'cmdline').read_bytes();ticks=(proc/'stat').read_text().split()[21]
except FileNotFoundError:
    print('테스트가 이미 종료됐습니다.');record.unlink();raise SystemExit(0)
if b'/experiments/camera1_center_follow/runner.py'not in cmd or ticks!=data['start_ticks']:
    raise SystemExit('테스트 프로세스 정보가 달라 종료하지 않았습니다.')
os.kill(pid,signal.SIGINT)
print('카메라 중앙선 테스트 종료 중...',flush=True)
with record.with_name('.camera1_center_test.lock').open('a')as handle:
    deadline=time.monotonic()+20
    while True:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(handle,fcntl.LOCK_UN)
            break
        except BlockingIOError:
            if time.monotonic()>=deadline:raise SystemExit('종료 대기 시간이 초과됐습니다. 테스트 기록을 확인하세요.')
            time.sleep(.05)
print('카메라 중앙선 테스트 종료 완료.')
PY
