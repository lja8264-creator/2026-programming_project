#!/usr/bin/env bash
set -eo pipefail
workspace="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /usr/bin/python3 - "$workspace" <<'PY'
import fcntl,os,signal,sys,time
from pathlib import Path
workspace=Path(sys.argv[1]);record=workspace/'.auto_parking.pid'
if not record.exists():raise SystemExit('실행 중인 자동 주차 세션 기록이 없습니다.')
pid=int(record.read_text().strip())
try:arguments=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
except FileNotFoundError:raise SystemExit('자동 주차 세션은 이미 종료됐습니다.')
if str(workspace/'tools/run_auto_parking.py').encode() not in arguments:
    raise SystemExit('PID가 자동 주차 세션과 일치하지 않습니다. 다른 프로세스는 종료하지 않았습니다.')
os.kill(pid,signal.SIGTERM)
with (workspace/'.auto_parking.lock').open('a') as lock:
    deadline=time.monotonic()+15
    while time.monotonic()<deadline:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:time.sleep(.1)
    else:raise SystemExit('종료 대기 시간이 지났습니다. ~/.ros/morai_parking/mission.log를 확인하세요.')
print('자동 주차 세션을 종료했습니다. 별도로 실행했던 카메라는 유지했습니다.')
PY
