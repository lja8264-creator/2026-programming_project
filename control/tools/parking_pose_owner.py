#!/usr/bin/env python3
"""Own only the standalone read-only pose receiver; hand it to navigation."""
import argparse
import json
import os
from pathlib import Path
import signal
import time

MODULE='morai_vehicle_interface.vehicle_state_publisher'
DEFAULT=Path(__file__).resolve().parents[1]/'.parking_pose_source.json'


def identity(pid):
    root=Path('/proc')/str(int(pid))
    if root.stat().st_uid!=os.getuid():raise ValueError('Different process owner')
    command=(root/'cmdline').read_bytes().split(b'\0')
    if b'-m' not in command or command[command.index(b'-m')+1]!=MODULE.encode():
        raise ValueError('Not a standalone pose receiver')
    start=int((root/'stat').read_text().rsplit(') ',1)[1].split()[19])
    return dict(pid=int(pid),start=start)


def matching(record):
    try:return identity(record['pid'])=={k:record[k] for k in ('pid','start')}
    except (OSError,ValueError,KeyError):return False


def register(pid,owner,path=DEFAULT):
    record=dict(identity(pid),owner=int(owner))
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(record)+'\n');tmp.replace(path)


def stop(path=DEFAULT,only_pid=None):
    if not path.exists():return
    record=json.loads(path.read_text())
    if only_pid is not None and record.get('pid')!=int(only_pid):return
    if matching(record):
        os.kill(record['pid'],signal.SIGINT);deadline=time.monotonic()+3
        while matching(record) and time.monotonic()<deadline:time.sleep(.05)
        if matching(record):os.kill(record['pid'],signal.SIGTERM)
    path.unlink(missing_ok=True)


def owned_record(pid,owner,path=DEFAULT):
    try:
        record=json.loads(path.read_text())
        return record.get('pid')==int(pid) and record.get('owner')==int(owner)
    except (OSError,ValueError):return False


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',type=int);p.add_argument('--owner',type=int,default=0)
    p.add_argument('--handoff',action='store_true');p.add_argument('--only-pid',type=int)
    p.add_argument('--check-record',type=int);args=p.parse_args()
    if args.register:register(args.register,args.owner)
    elif args.handoff:stop(only_pid=args.only_pid)
    elif args.check_record:raise SystemExit(0 if owned_record(args.check_record,args.owner) else 1)
    else:p.error('Choose --register or --handoff')
