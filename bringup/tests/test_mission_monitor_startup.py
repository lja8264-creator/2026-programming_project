"""The test recorder must never stop a mission which has already auto-started."""
import importlib.util,json,os,subprocess,sys
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('mission_monitor',ROOT/'tools/monitor_morai_mission.py')
monitor=importlib.util.module_from_spec(spec);spec.loader.exec_module(monitor)


@pytest.mark.parametrize('domain',[None,'188'])
@pytest.mark.parametrize('tool',['monitor_morai_mission.py','verify_conditional_recovery.py'])
def test_import_does_not_change_the_callers_ros_isolation(domain,tool):
    env=dict(os.environ)
    if domain is None:env.pop('ROS_DOMAIN_ID',None)
    else:env['ROS_DOMAIN_ID']=domain
    env['ROS_AUTOMATIC_DISCOVERY_RANGE']='OFF'
    code="""
import importlib.util,os,sys
before=dict(os.environ)
spec=importlib.util.spec_from_file_location('mission_monitor',sys.argv[1])
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
assert dict(os.environ)==before, 'Import changed process configuration'
"""
    subprocess.run([sys.executable,'-c',code,str(ROOT/'tools'/tool)],env=env,check=True)


def test_recorded_healthy_moving_mission_satisfies_resume_before_the_startup_deadline():
    capture=ROOT/'verification/steering30_morai.jsonl'
    if not capture.exists():pytest.skip('Live startup recording is not present')
    rows=[json.loads(line) for line in capture.read_text().splitlines()]
    running=next(row for row in rows if row['elapsed_s']>5. and row['controller'].get('active') and row['pose'][3]>1.)
    assert monitor.resume_action(running['controller'],running['safety'],running['pose'][3],.05)=='ALREADY_ACTIVE'


def test_stale_active_feedback_does_not_authorize_starting_a_moving_vehicle():
    controller=dict(active=True,started=True)
    clear=dict(input_valid=True,emergency=False)
    assert monitor.resume_action(controller,clear,8.3,1.)=='WAIT'
    assert monitor.resume_action(dict(active=False,started=False),clear,8.3,.05)=='WAIT'
    assert monitor.resume_action(dict(active=False,started=False),clear,0.,.05)=='START'


@pytest.mark.parametrize('safety',[None,dict(input_valid=False),dict(input_valid=True,emergency=True)])
def test_inactive_controller_still_requires_clear_fresh_inputs(safety):
    assert monitor.resume_action(dict(active=False,started=True),safety,0.,.05)=='WAIT'


@pytest.mark.parametrize('ages',[dict(controller_age=999.),dict(controller_age=.05,state_age=1.),
    dict(controller_age=.05,safety_age=1.)])
def test_stale_recorder_snapshots_never_request_a_start(ages):
    assert monitor.resume_action(dict(active=False,started=True),dict(input_valid=True,emergency=False),0.,**ages)=='WAIT'
