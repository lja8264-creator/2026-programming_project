"""First-hit diagnostics must retain continuous and predicted contributors."""
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from morai_common.collision import collision_mask
from morai_common.safety import VehicleEnvelope, arrival_times, braking_envelope
from morai_vehicle_interface.vehicle_command_bridge import safety_latch_evidence


def header(nanoseconds, frame='mgeo_local'):
    return SimpleNamespace(frame_id=frame, stamp=SimpleNamespace(
        sec=nanoseconds//10**9, nanosec=nanoseconds%10**9))


def inputs(pose, speed, requested, angle, *, stamp=10*10**9):
    state=SimpleNamespace(header=header(stamp), map_id=1,
        pose=SimpleNamespace(position=SimpleNamespace(x=pose[0],y=pose[1]),
            orientation=SimpleNamespace(x=0.,y=0.,z=math.sin(pose[2]/2),w=math.cos(pose[2]/2))),
        twist=SimpleNamespace(linear=SimpleNamespace(x=speed)))
    command=SimpleNamespace(header=header(stamp),target_speed_mps=requested,steering_tire_angle=angle)
    tracked=SimpleNamespace(header=header(stamp))
    return state,command,tracked


def config(envelope):
    return dict(wheelbase=envelope.wheelbase,safety_reaction_s=.35,
                safety_deceleration_mps2=2.,safety_clearance_m=1.5)


def observation(x, y=0., *, ident=2, source=32, velocity=(0.,0.)):
    return dict(id=ident,source_id=source,center=np.array([x,y,1.]),
                size=np.array([1.,1.,1.]),yaw=0.,velocity=np.asarray(velocity),extra_padding=0.)


def test_recorded_continuous_interval_recovers_source_eleven_with_clear_start_footprint():
    path=Path(__file__).resolve().parents[1]/'verification/steering30_latch_exact.json'
    if not path.exists():pytest.skip('Recorded first-hit interval evidence unavailable')
    saved=json.loads(path.read_text());objects=copy.deepcopy(saved['objects'])
    for obj in objects:
        for key in ('center','size','polygon','velocity'):
            if obj.get(key) is not None:obj[key]=np.asarray(obj[key],float)
    envelope=VehicleEnvelope(**saved['vehicle_envelope'])
    pose=np.asarray(saved['pose']);speed=saved['speed_mps'];requested=saved['requested_speed_mps']
    result=braking_envelope(np.r_[pose,speed],objects,envelope,requested,
        saved['measured_curvature'],saved['braking_result']['sensor_age_s'])
    assert result==saved['braking_result']
    station=result['clearance_m'];curvature=saved['envelope_curvature']
    local=np.array([math.sin(curvature*station)/curvature,(1.-math.cos(curvature*station))/curvature])
    c,s=math.cos(pose[2]),math.sin(pose[2]);point=local@np.array([[c,s],[-s,c]])+pose[:2]
    angle=pose[2]+curvature*station
    times=arrival_times(np.array([station]),speed,max(speed,requested,.3))
    _,present=collision_mask([point],[angle],objects,envelope,return_obstacles=True)
    _,predicted=collision_mask([point],[angle],objects,envelope,times,return_obstacles=True)
    assert not (present|predicted).any(), 'The old single-footprint diagnostic must reproduce the missing IDs'
    state,command,tracked=inputs(pose,speed,requested,saved['steering_tire_angle'])
    cfg=dict(saved['braking_policy'],wheelbase=envelope.wheelbase)
    evidence=safety_latch_evidence(state,command,tracked,objects,result,
        saved['measured_curvature'],saved['captured_at'],cfg,envelope)
    assert evidence['blocking_obstacle_ids']==[11]
    assert evidence['braking_result']==result


def test_legacy_sampled_body_hit_ids_are_unchanged():
    envelope=VehicleEnvelope(continuous_polygon_sweep=False)
    objects=[observation(10.),observation(30.,ident=3,source=99)]
    pose=np.array([0.,0.,0.,8.])
    result=braking_envelope(pose,objects,envelope,8.,sensor_age=.1)
    assert result['emergency']
    state,command,tracked=inputs(pose[:3],pose[3],8.,0.)
    evidence=safety_latch_evidence(state,command,tracked,objects,result,0.,10.,config(envelope),envelope)
    assert evidence['blocking_obstacle_ids']==[32]
    assert evidence['braking_result']==result


@pytest.mark.parametrize('continuous',[False,True])
def test_moving_obstacle_predicted_hit_keeps_original_arrival_times(continuous):
    envelope=VehicleEnvelope(continuous_polygon_sweep=continuous)
    objects=[observation(12.,4.,source=91,velocity=(0.,-2.))]
    pose=np.array([0.,0.,0.,5.])
    result=braking_envelope(pose,objects,envelope,5.)
    assert result['emergency'] and result['clearance_m'] is not None
    station=np.array([result['clearance_m']])
    assert not collision_mask(np.c_[station,np.zeros(1)],np.zeros(1),objects,envelope).any()
    state,command,tracked=inputs(pose[:3],pose[3],5.,0.)
    evidence=safety_latch_evidence(state,command,tracked,objects,result,0.,10.,config(envelope),envelope)
    assert evidence['blocking_obstacle_ids']==[91]
    assert evidence['braking_result']==result
