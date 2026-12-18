"""Run the actual launcher with inert dependencies; never start ROS or MORAI."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import pytest


@pytest.mark.parametrize('arguments,expected',[([],True),(['auto_start:=false'],False)])
def test_driving_launcher_starts_new_goals_and_allows_preview_override(tmp_path,arguments,expected):
    root=Path(__file__).resolve().parents[1]
    launcher=tmp_path/'run_lattice_follow.sh'
    shutil.copyfile(root/'run_lattice_follow.sh',launcher)
    (tmp_path/'tools').mkdir()
    (tmp_path/'tools/morai_sensor_cpu.py').write_text('pass\n')
    target=tmp_path/'run_map_obstacles.sh'
    target.write_text('#!'+sys.executable+'\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    target.chmod(0o755)
    result=subprocess.run(['bash',str(launcher),*arguments],check=True,capture_output=True,text=True)
    effective=dict(token.split(':=',1)for token in json.loads(result.stdout)if ':='in token)
    assert effective['auto_start']==str(expected).lower()
    assert effective['drive_enabled']=='true'
