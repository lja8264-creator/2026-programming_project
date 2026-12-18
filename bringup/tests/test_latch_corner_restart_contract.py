"""A stopped CLEAR result must not erase a real turning-brake emergency."""
import json
from pathlib import Path
import numpy as np
import pytest
from morai_common.safety import VehicleEnvelope,braking_envelope


def scene():
    data=json.loads((Path(__file__).parent/'fixtures/latch_corner_20261101.json').read_text())
    obstacles=[]
    for value in data['objects']:
        obj=dict(value)
        for key in ('center','size','polygon','velocity'):
            if obj.get(key) is not None:obj[key]=np.asarray(obj[key],float)
        obstacles.append(obj)
    policy=data['braking_policy']
    return data,obstacles,dict(envelope=VehicleEnvelope(**data['vehicle_envelope']),
        sensor_age=data['braking_result']['sensor_age_s'],reaction=policy['safety_reaction_s'],
        deceleration=policy['safety_deceleration_mps2'],clearance=policy['safety_clearance_m'])


def test_recorded_measured_motion_emergency_remains_authoritative():
    data,objects,kwargs=scene()
    measured=braking_envelope(data['pose']+[data['speed_mps']],objects,
        requested_speed=data['requested_speed_mps'],curvature=data['measured_curvature'],**kwargs)
    assert measured==data['braking_result']
    assert measured['emergency'] and measured['clearance_m']==pytest.approx(5.8)
    commanded=braking_envelope(data['pose']+[data['speed_mps']],objects,
        requested_speed=data['requested_speed_mps'],curvature=data['commanded_curvature'],**kwargs)
    assert not commanded['emergency']  # Replacing measured motion hides this real guard trigger.


def test_stopped_straight_clear_does_not_certify_restart_steering_at_cruise():
    data,objects,kwargs=scene();pose=data['pose']+[0.];cruise=30/3.6
    straight=braking_envelope(pose,objects,requested_speed=cruise,curvature=0.,**kwargs)
    turning=braking_envelope(pose,objects,requested_speed=cruise,curvature=data['measured_curvature'],**kwargs)
    assert straight['reason']=='CLEAR' and straight['speed_cap_mps']==cruise
    assert not turning['emergency'] and 0.<turning['speed_cap_mps']<cruise
    assert turning['clearance_m']==pytest.approx(5.8)
