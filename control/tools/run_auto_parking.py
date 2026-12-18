#!/usr/bin/env python3
"""Own process groups for auto-parking; reuse separately running cameras."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

parser=argparse.ArgumentParser();parser.add_argument('--drive',action='store_true');args=parser.parse_args()
workspace=Path(__file__).resolve().parents[1];children=[];stopping=False
record=workspace/'.auto_parking.pid';record.write_text(str(os.getpid()))
def stop(signum=None,frame=None):
    global stopping
    stopping=True
for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,stop)
def spawn(command,log_name=None,env=None):
    log=None
    if log_name:
        directory=Path.home()/'.ros/morai_parking';directory.mkdir(parents=True,exist_ok=True)
        log=(directory/log_name).open('w')
    child=subprocess.Popen(command,cwd=workspace,start_new_session=True,
                           stdout=log,stderr=subprocess.STDOUT if log else None,env=env)
    if log:log.close()
    children.append(child);return child
def available_lock(path):
    with path.open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);return True
        except BlockingIOError:return False
try:
    mission=['/usr/bin/python3','-m','morai_camera.parking_mission_node','--config',str(workspace/'config/auto_parking.json')]
    if args.drive:mission.append('--drive')
    spawn(mission,'mission.log')
    config=json.loads((workspace/'config/auto_parking.json').read_text())
    needs_markings=config.get('parking_space_mode','marked') in ('marked','mapped_markings','camera_markings') or config.get('show_parking_markings',False)
    if needs_markings and available_lock(workspace/'.parking_recognition.lock'):
        excluded=[str(i) for i in config.get('parking_excluded_camera_ids',[5])]
        spawn([str(workspace/'run_parking_recognition.sh')]+(['--exclude-camera-id']+excluded if excluded else []),'recognition.log',
            env={**os.environ,'PARKING_POSE_RECEIVER':'external'})
    spawn([str(workspace/'run_map_obstacles.sh'),'morai_lidar_bursts:=true','lidar_cut_angle:=6.19591884457987',
        'lidar_sensor_x:=1.066','lidar_sensor_y:=-0.005','lidar_sensor_z:=1.535','follow_lattice_route:=false','parking_control:=true',
        'inspection_only:=false','lattice_enabled:=false','fixed_speed:=false','drive_enabled:=false',
        'max_speed_kmh:=8.0','command_port:=19093','auto_start:=false','append_goals:=false',
        'safety_latch_enabled:=false','traffic_light_fsm:=true','traffic_signal_source:=simulator_udp',
        'simulator_three_lamp_left_on_green:=true','rviz:=false'])
    spawn(['rviz2','-d',str(workspace/'config/auto_parking.rviz')])
    print(f'Auto parking drive_enabled={args.drive}; RViz 2D Goal Pose registers the directed entrance.',flush=True)
    while not stopping and all(child.poll() is None for child in children):time.sleep(.1)
    for child in children:
        if child.poll() is not None:print(f'Auto parking child exited: {child.args[0]} pid={child.pid} code={child.returncode}',flush=True)
finally:
    for child in children:
        try:os.kill(child.pid,signal.SIGINT)
        except ProcessLookupError:pass
    deadline=time.monotonic()+8
    while time.monotonic()<deadline and any(c.poll() is None for c in children):time.sleep(.05)
    for child in children:
        # A process group may still hold locks even after its launcher exits.
        try:os.killpg(child.pid,signal.SIGTERM)
        except ProcessLookupError:pass
    for child in children:
        try:child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            child.wait()
    if record.exists() and record.read_text().strip()==str(os.getpid()):record.unlink()
