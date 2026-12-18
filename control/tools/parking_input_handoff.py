#!/usr/bin/env python3
"""Hand a workspace-owned read-only parking input stack to navigation."""
import os
from pathlib import Path
import signal,time

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=(
    Path('rear_parking/scripts/start_morai_parking_inputs.sh'),
    Path('rear_parking/scripts/start_morai_v18_sac.sh'),
)

def identity(pid,workspace=ROOT):
    proc=Path('/proc')/str(pid)
    if proc.stat().st_uid!=os.getuid():raise ValueError('Different process owner')
    args=[p.decode()for p in(proc/'cmdline').read_bytes().split(b'\0')if p]
    if not args or Path(args[0]).name not in ('bash','sh'):raise ValueError('Not the parking input launcher')
    cwd=(proc/'cwd').resolve();expected={(workspace/s).resolve() for s in SCRIPTS}
    if not any((Path(arg)if Path(arg).is_absolute()else cwd/arg).resolve() in expected for arg in args[1:]):
        raise ValueError('Different launcher')
    return (int(pid),(proc/'stat').read_text().rsplit(') ',1)[1].split()[19])

def handoff(workspace=ROOT):
    records=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:records.append(identity(int(proc.name),workspace))
        except (OSError,ValueError):continue
    for pid,start in records:
        try:
            if identity(pid,workspace)!=(pid,start):continue
        except (OSError,ValueError):continue
        os.kill(pid,signal.SIGINT)
        deadline=time.monotonic()+12
        while time.monotonic()<deadline:
            try:
                if identity(pid,workspace)!=(pid,start):break
            except (OSError,ValueError):break
            time.sleep(.05)
        else:raise RuntimeError('Parking input stack did not stop; refusing duplicate navigation inputs')
        print('Read-only parking inputs handed to navigation:',pid,flush=True)
    return records

if __name__=='__main__':handoff()
