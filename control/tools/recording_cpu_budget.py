#!/usr/bin/env python3
"""Bound GNOME software recording while this project runs; no vehicle commands."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = Path.home() / '.ros/morai_navigation/recording_cpu_budget.json'
RECORDER = '/usr/share/gnome-shell/org.gnome.Shell.Screencast'
COMPONENTS = {'LABELING_FINAL.py', 'runner.py', 'app.py', 'far_node.py',
              'far_camera.launch.py', 'lattice_route_planner', 'merge_coordinator',
              'run_lattice_follow.sh', 'run_camera5_center_test.sh',
              'run_labeling_final.sh', 'run_lane_roi_far.sh'}


def identity(pid):
    try:
        p = Path(f'/proc/{pid}')
        if p.stat().st_uid != os.getuid():
            return None
        fields = (p / 'stat').read_text().rsplit(') ', 1)[1].split()
        return None if fields[0] == 'Z' else int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def commands():
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        pid = int(p.name)
        if identity(pid) is None:
            continue
        try:
            yield pid, (p / 'cmdline').read_bytes().decode().split('\0')[:-1]
        except (OSError, UnicodeError):
            continue


def project_command(args):
    return any(arg.startswith(str(ROOT) + '/') and Path(arg).name in COMPONENTS
               for arg in args)


def recorder_command(args):
    return len(args) >= 3 and Path(args[0]).name in {'gjs', 'gjs-console'} and RECORDER in args[1:]


class Budget:
    def __init__(self):
        self.records = {}

    def limit(self, pid):
        birth = identity(pid)
        if birth is None:
            return
        key = (pid, birth)
        if key not in self.records:
            original = set(os.sched_getaffinity(pid))
            if len(original) <= 4:
                return
            self.records[key] = {'base': original, 'mask': set(sorted(original)[:4]), 'threads': {}}
        record = self.records[key]
        for path in Path(f'/proc/{pid}/task').iterdir():
            tid = int(path.name)
            try:
                thread_birth = identity(tid)
                if thread_birth is None or identity(pid) != birth:
                    continue
                previous = set(os.sched_getaffinity(tid))
                if tid not in record['threads']:
                    # New encoder workers inherit the already bounded main thread.
                    undo = record['base'] if previous == record['mask'] else previous
                    record['threads'][tid] = (thread_birth, set(undo))
                target = previous & record['mask']
                if target and target != previous:
                    os.sched_setaffinity(tid, target)
            except (ProcessLookupError, FileNotFoundError):
                continue

    def restore(self):
        for (pid, birth), record in self.records.items():
            if identity(pid) != birth:
                continue
            for tid, (thread_birth, original) in record['threads'].items():
                try:
                    if identity(tid) == thread_birth:
                        # Respect a later manual affinity change.
                        current = set(os.sched_getaffinity(tid))
                        if current and current == original & record['mask']:
                            os.sched_setaffinity(tid, original)
                except (ProcessLookupError, FileNotFoundError):
                    continue


def watch():
    STATE.parent.mkdir(parents=True, exist_ok=True)
    with STATE.with_suffix('.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        STATE.write_text(json.dumps({'pid': os.getpid(), 'birth': identity(os.getpid()),
                                     'root': str(ROOT)}) + '\n')
        budget = Budget()
        stopped = False
        def stop(*_):
            nonlocal stopped
            stopped = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        last_active = time.monotonic()
        try:
            while not stopped:
                current = list(commands())
                if any(project_command(args) for _, args in current):
                    last_active = time.monotonic()
                if time.monotonic() - last_active > 10:
                    break
                for pid, args in current:
                    if recorder_command(args):
                        try:
                            budget.limit(pid)
                        except (ProcessLookupError, FileNotFoundError):
                            pass
                time.sleep(1)
        finally:
            budget.restore()
            STATE.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['start', 'stop', 'watch'])
    args = parser.parse_args()
    if args.action == 'start':
        logdir = ROOT / 'logs'
        logdir.mkdir(exist_ok=True)
        with (logdir / 'recording_cpu_budget.log').open('a') as log:
            subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'watch'],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                             start_new_session=True, close_fds=True)
    elif args.action == 'stop':
        if STATE.exists():
            record = json.loads(STATE.read_text())
            if identity(record['pid']) == record['birth']:
                os.kill(record['pid'], signal.SIGTERM)
    else:
        watch()


if __name__ == '__main__':
    main()
