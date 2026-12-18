#!/usr/bin/env python3
"""Bound verified MORAI R1.H3 sensor spin threads to one logical CPU.

Conservative opt-in launcher helper for this 16-CPU workstation. Never changes
the main/render/job workers, process priority, GPU settings, or sensor periods.
Original per-thread affinity is saved with process/thread birth identities.
"""
import argparse
import json
import os
from pathlib import Path
import time

VERSION='Simulator_v.R1.260701.H3_Linux'
STATE=Path.home()/'.ros/morai_navigation/morai_sensor_affinity.json'


def snapshot(pid):
    result={}
    for directory in Path(f'/proc/{pid}/task').iterdir():
        try:
            text=(directory/'stat').read_text();name,rest=text.split(' (',1)[1].rsplit(') ',1)
            fields=rest.split();tid=int(directory.name)
            result[tid]=dict(name=name,ticks=int(fields[11])+int(fields[12]),start=int(fields[19]))
        except (OSError,ValueError,IndexError):continue
    return result


def select_group(pid,first,second,third,period,hz):
    """Only the observed five unnamed, co-created, continuously busy threads."""
    if pid not in first or pid not in third or first[pid]['start']!=third[pid]['start']:return []
    name=third[pid]['name'];group=[]
    for tid,c in third.items():
        if tid==pid or tid not in first or tid not in second:continue
        a,b=first[tid],second[tid]
        if not a['start']==b['start']==c['start'] or c['name']!=name:continue
        if min(b['ticks']-a['ticks'],c['ticks']-b['ticks'])>=.8*period*hz:group.append(tid)
    if len(group)!=5 or max(group)-min(group)>8:return []
    births=[third[t]['start']for t in group]
    # The same five sensor threads take 60ms to start on a loaded launch.
    # Keep the exact count/name/busy/adjacent-TID checks; allow 100ms births.
    if max(births)-min(births)>.1*hz or min(births)<=third[pid]['start']:return []
    return sorted(group)


def same_process(record):
    try:
        pid=record['pid'];current=snapshot(pid)
        return (VERSION in str(Path(f'/proc/{pid}/exe').readlink()) and
                current[pid]['start']==record['process_start'])
    except (OSError,KeyError):return False


def restore(record):
    if not same_process(record):return
    current=snapshot(record['pid'])
    for key,info in record['threads'].items():
        tid=int(key)
        if tid in current and current[tid]['start']==info['start']:
            os.sched_setaffinity(tid,set(info['affinity']))


def apply_group(pid,group,observations,state_path=STATE):
    """Identity recheck, atomic state save, rollback on any partial failure."""
    if len(group)!=5 or pid in group:raise RuntimeError('Expected five non-main threads')
    current=snapshot(pid)
    if pid not in current or any(t not in current or current[t]['start']!=observations[t]['start']for t in group):
        raise RuntimeError('Thread identity changed before affinity update')
    allowed=os.sched_getaffinity(pid)
    if allowed!=set(range(16)):raise RuntimeError('Unvalidated CPU layout; affinity unchanged')
    target=max(allowed)
    record=dict(pid=pid,process_start=current[pid]['start'],cpu=target,version=VERSION,
        threads={str(t):dict(start=current[t]['start'],affinity=sorted(os.sched_getaffinity(t)))for t in group})
    changed=[]
    try:
        for tid in group:os.sched_setaffinity(tid,{target});changed.append(tid)
        state_path.parent.mkdir(parents=True,exist_ok=True)
        temporary=state_path.with_suffix('.tmp');temporary.write_text(json.dumps(record,indent=2)+'\n');temporary.replace(state_path)
    except Exception:
        current=snapshot(pid)
        for tid in changed:
            if tid in current and current[tid]['start']==record['threads'][str(tid)]['start']:
                os.sched_setaffinity(tid,set(record['threads'][str(tid)]['affinity']))
        raise
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true');parser.add_argument('--restore',action='store_true')
    args=parser.parse_args()
    if args.apply==args.restore:parser.error('Choose --apply or --restore')
    old=json.loads(STATE.read_text())if STATE.exists()else None
    if args.restore:
        if old:restore(old);STATE.unlink(missing_ok=True)
        print('MORAI sensor thread affinity restored where identities still match.');return
    if old and same_process(old):
        current=snapshot(old['pid'])
        if all(int(k)in current and current[int(k)]['start']==v['start'] and
               os.sched_getaffinity(int(k))=={old['cpu']}for k,v in old['threads'].items()):
            print(f"MORAI sensor CPU budget already active: 5 threads on CPU {old['cpu']}.");return
        restore(old)
    matches=[]
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit():continue
        try:
            executable=str((directory/'exe').readlink())
            if directory.stat().st_uid==os.getuid() and VERSION in executable and executable.endswith('/Simulator.x86_64'):
                matches.append(int(directory.name))
        except OSError:continue
    if len(matches)!=1:
        print('MORAI sensor CPU budget skipped: no unique supported simulator process.');return
    pid=matches[0];period=.5;hz=os.sysconf('SC_CLK_TCK')
    first=snapshot(pid);time.sleep(period);second=snapshot(pid);time.sleep(period);third=snapshot(pid)
    group=select_group(pid,first,second,third,period,hz)
    if not group:
        print('MORAI sensor CPU budget skipped: verified five-thread spin signature absent.');return
    record=apply_group(pid,group,third)
    print(f"MORAI sensor CPU budget active: 5 spin threads on CPU {record['cpu']}; original affinity saved at {STATE}.")


if __name__=='__main__':main()
