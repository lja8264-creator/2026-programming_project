"""Handoff recognizes only this workspace's launcher, never arbitrary PIDs."""
import importlib.util,os,subprocess,time
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('parking_input_handoff',Path(__file__).resolve().parents[1]/'tools/parking_input_handoff.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_arbitrary_shell_is_not_a_pipeline(tmp_path):
    p=subprocess.Popen(['bash','-c','sleep 5'])
    try:
        with pytest.raises(ValueError):m.identity(p.pid,tmp_path)
        assert p.poll()is None
    finally:p.terminate();p.wait(timeout=3)

def test_only_matching_workspace_launcher_is_stopped(tmp_path):
    script=tmp_path/m.SCRIPT;script.parent.mkdir(parents=True)
    script.write_text("trap 'exit 0' INT TERM\nwhile true; do sleep 0.1; done\n")
    p=subprocess.Popen(['bash',str(script)])
    try:
        time.sleep(.1)
        with pytest.raises(ValueError):m.identity(p.pid,tmp_path/'other')
        assert m.identity(p.pid,tmp_path)[0]==p.pid
        assert m.handoff(tmp_path)[0][0]==p.pid
        p.wait(timeout=3)
    finally:
        if p.poll()is None:p.terminate();p.wait(timeout=3)
