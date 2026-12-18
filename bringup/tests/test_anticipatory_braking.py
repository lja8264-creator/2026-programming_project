"""Early PID braking preserves the independent hard envelope and cruise."""
import numpy as np
import pytest
from morai_common.safety import VehicleEnvelope,braking_envelope,anticipatory_braking_cap
from morai_vehicle_interface.longitudinal_control import SpeedPID

def box(x=30.,y=0.):return dict(id=1,center=np.array([x,y,1.]),size=np.array([4.,2.,2.]),yaw=0.)

def run(enabled):
    env=VehicleEnvelope(continuous_polygon_sweep=True);obs=[box()]
    pid=SpeedPID(max_accel=2.,max_decel=2.,deceleration_feedforward=True)
    ego=np.zeros(4);applied=0.;emergencies=[]
    for i in range(600):
        hard=braking_envelope(ego,obs,env,60/3.6,0.,.15,.35,2.,1.)
        if hard['emergency']:emergencies.append(hard);break
        target=hard['speed_cap_mps']
        if enabled:target=min(target,anticipatory_braking_cap(ego,obs,env,60/3.6,0.,.15,deceleration=1.,preview_s=.5,speed_reserve=1.)['speed_cap_mps'])
        command=pid.update(target,ego[3],1000+i*.05);applied+=(command-applied)*.05/.15
        ego[3]=max(0.,ego[3]+applied*.05);ego[0]+=ego[3]*.05
    return ego,emergencies

def test_delayed_pid_approaches_obstacle_without_entering_hard_emergency():
    _,before=run(False);ego,after=run(True)
    assert before and not after and ego[3]<.05
    assert ego[0]<23. # Actual front remains short of the same clearance threshold.

def test_clear_straight_retains_sixty():
    assert anticipatory_braking_cap(np.zeros(4),[],VehicleEnvelope(),60/3.6,0.,.15)['speed_cap_mps']==60/3.6

def test_gentle_restart_near_visible_blocker_reserves_only_the_obstacle_limit():
    env = VehicleEnvelope()
    pose = np.zeros(4)
    requested = .15
    for distance in (5., 7., 12.):
        objects = [box(distance)]
        physical = braking_envelope(pose, objects, env, requested, sensor_age=.3,
                                    deceleration=1., clearance=1.)
        expected = min(requested, max(0., physical['safe_speed_limit_mps'] - 1.))
        actual = anticipatory_braking_cap(pose, objects, env, requested, 0., .3,
                                          deceleration=1., clearance=1., speed_reserve=1.)
        assert actual['speed_cap_mps'] == pytest.approx(expected)
    assert expected == requested

def test_measured_turn_trend_is_anticipated_before_current_arc_hits():
    env=VehicleEnvelope(continuous_polygon_sweep=True);pose=np.array([0.,0.,0.,5.]);obs=[box(15.,3.)]
    normal=anticipatory_braking_cap(pose,obs,env,60/3.6,0.,.15)
    turning=anticipatory_braking_cap(pose,obs,env,60/3.6,0.,.15,curvature_rate=.08)
    assert turning['speed_cap_mps']<normal['speed_cap_mps']

def test_hard_emergency_is_not_relaxed_by_soft_speed_policy():
    env=VehicleEnvelope();pose=np.array([0.,0.,0.,8.]);obs=[box(6.,0.)]
    before=braking_envelope(pose,obs,env,60/3.6,0.,.15)
    anticipatory_braking_cap(pose,obs,env,60/3.6,0.,.15)
    assert before==braking_envelope(pose,obs,env,60/3.6,0.,.15) and before['emergency']

@pytest.mark.parametrize('preview,reserve',[(-.1,.5),(.6,.5),(.25,2.)])
def test_invalid_prediction_policy_is_rejected(preview,reserve):
    with pytest.raises(ValueError):anticipatory_braking_cap(np.zeros(4),[],VehicleEnvelope(),10.,0.,.15,preview_s=preview,speed_reserve=reserve)

from test_traffic_fsm_bridge import bridge

def test_zero_soft_ceiling_holds_without_disengaging_and_can_resume(bridge):
    n,sent=bridge;n.cfg['anticipatory_braking_enabled']=True
    n.command.stop=False;n.command.target_speed_mps=1.;n.state.twist.linear.x=.05
    n.safety=lambda command:dict(input_valid=True,reason='CLEAR',emergency=False,emergency_latched=False,safe_speed_limit_mps=1.,speed_cap_mps=0.)
    n.tick();assert n.active and not n.blocked and sent[-1]['stop']
    n.safety=lambda command:dict(input_valid=True,reason='CLEAR',emergency=False,emergency_latched=False,safe_speed_limit_mps=1.,speed_cap_mps=1.)
    n.tick();assert n.active and not n.blocked and not sent[-1]['stop']

def test_zero_command_alignment_does_not_freeze_existing_steering(bridge):
    n,sent=bridge;n.cfg['anticipatory_braking_enabled']=True
    n.command.stop=False;n.command.target_speed_mps=0.;n.state.twist.linear.x=0.
    n.safety=lambda command:dict(input_valid=True,reason='CLEAR',emergency=False,emergency_latched=False,safe_speed_limit_mps=1.,speed_cap_mps=0.)
    n.tick();assert n.active and not sent[-1]['stop']

def test_actual_stop_input_reproduces_and_keeps_hard_emergency_authority():
    import json
    from pathlib import Path
    data=json.loads((Path(__file__).parent/'fixtures/guard_braking_event_20261110.json').read_text())
    objects=data['objects']
    for ob in objects:
        for key in ['center','size','polygon','velocity','support']:
            if ob.get(key)is not None:ob[key]=np.asarray(ob[key],float)
    env=VehicleEnvelope(**data['envelope']);pose=np.array(data['pose'])
    hard=braking_envelope(pose,objects,env,data['requested_speed'],data['curvature'],data['sensor_age'],.35,2.,1.)
    assert hard==data['expected'] and hard['clearance_m']==17.5 and hard['emergency']
    soft=anticipatory_braking_cap(pose,objects,env,60/3.6,data['curvature'],data['sensor_age'])
    assert 0<soft['speed_cap_mps']<hard['safe_speed_limit_mps']-.5
    assert 'emergency'not in soft # A lower target never cancels a real emergency.

@pytest.mark.parametrize('curvature,rate',[(.004,-.04),(-.004,.04),(.016,-.0056),(-.016,.0056)])
def test_unwinding_does_not_invent_opposite_wall_turn(curvature,rate):
    r=anticipatory_braking_cap(np.array([0.,0.,0.,8.]),[],VehicleEnvelope(),60/3.6,
        curvature,.15,curvature_rate=rate,preview_s=.5)
    assert r['hypotheses']==[curvature]
    assert r['speed_cap_mps']==60/3.6

def test_unwind_does_not_brake_for_wall_only_on_invented_reverse_arc():
    pose=np.array([0.,0.,0.,5.]);env=VehicleEnvelope(continuous_polygon_sweep=True)
    wall=[box(15.,-3.)]
    old_opposite=anticipatory_braking_cap(pose,wall,env,60/3.6,-.016,.15,preview_s=.5)
    corrected=anticipatory_braking_cap(pose,wall,env,60/3.6,.004,.15,curvature_rate=-.04,preview_s=.5)
    assert corrected['speed_cap_mps']>old_opposite['speed_cap_mps']
    assert corrected['speed_cap_mps']==60/3.6
    assert not braking_envelope(pose,wall,env,60/3.6,.004,.15)['emergency']
