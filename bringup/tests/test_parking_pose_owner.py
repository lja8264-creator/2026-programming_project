"""Source-receiver handoff must never signal arbitrary or reused processes."""
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import pytest

spec=importlib.util.spec_from_file_location('parking_pose_owner',Path(__file__).resolve().parents[1]/'tools/parking_pose_owner.py')
owner=importlib.util.module_from_spec(spec);spec.loader.exec_module(owner)


def test_arbitrary_process_record_is_removed_without_signalling(tmp_path):
    path=tmp_path/'owner.json';path.write_text(json.dumps(dict(pid=os.getpid(),start=0,owner=0)))
    with pytest.raises(ValueError):owner.identity(os.getpid())
    owner.stop(path)
    assert not path.exists()


def test_handoff_only_stops_registered_standalone_receiver(tmp_path):
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    child=subprocess.Popen([sys.executable,'-m',owner.MODULE,'--ros-args','-p',f'status_port:={port}'],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    path=tmp_path/'owner.json'
    try:
        owner.register(child.pid,os.getpid(),path)
        assert owner.matching(json.loads(path.read_text()))
        owner.stop(path,only_pid=child.pid+1)
        assert child.poll() is None and path.exists()
        owner.stop(path,only_pid=child.pid)
        child.wait(timeout=3);assert not path.exists()
    finally:
        if child.poll() is None:child.terminate();child.wait(timeout=3)
