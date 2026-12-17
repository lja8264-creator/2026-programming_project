"""Measured-state parking speed envelope, shared by Gym and MORAI (SI units)."""
import math
import numpy as np

SCHEMA = 'parking_maneuver_speed_v1'
MAX_COMMAND_MPS = 3. / 3.6


def validate_profile(config):
    sim=config['simulation'];profile=sim.get('maneuver_speed_profile')
    if profile is None:return
    keys=('final_speed_mps','final_distance_m','transition_distance_m',
          'turn_speed_mps','turn_start_rad','turn_full_rad')
    if not isinstance(profile,dict) or profile.get('schema')!=SCHEMA:
        raise ValueError('Unknown parking maneuver speed profile')
    if any(k not in profile for k in keys):raise ValueError('Incomplete maneuver speed profile')
    if any(k in sim for k in ('parking_speed_cap_mps','parking_slowdown_distance_m','parking_speed_transition_m')):
        raise ValueError('Do not mix legacy and maneuver speed profiles')
    values=[profile[k]for k in keys]
    if any(not isinstance(v,(int,float)) or not math.isfinite(v)for v in values):
        raise ValueError('Invalid maneuver speed profile')
    final,distance,transition,turn,start,full=values
    cap=sim.get('command_speed_cap_mps',config['vehicle']['max_speed'])
    if not (0<final<=1./3.6 and final<=turn<=2./3.6 and turn<=cap<=MAX_COMMAND_MPS
            and cap<=config['vehicle']['max_speed'] and min(distance,transition)>0
            and 0<=start<full<=config['vehicle']['max_steer']):
        raise ValueError('Invalid maneuver speed profile bounds')


def maneuver_cap(config,distance,measured_steer,requested_steer=None):
    """No path/hidden phase: goal distance and actual/requested wheel angle only."""
    p=config['simulation']['maneuver_speed_profile']
    cruise=config['simulation']['command_speed_cap_mps']
    distance=np.asarray(distance,float)
    steering=np.abs(np.asarray(measured_steer,float))
    if requested_steer is not None:steering=np.maximum(steering,np.abs(requested_steer))
    if not np.isfinite(distance).all() or np.any(distance<0) or not np.isfinite(steering).all():
        raise ValueError('Invalid measured parking speed inputs')
    fraction=np.clip((distance-p['final_distance_m'])/p['transition_distance_m'],0.,1.)
    distance_cap=p['final_speed_mps']+(cruise-p['final_speed_mps'])*fraction
    turning=np.clip((steering-p['turn_start_rad'])/(p['turn_full_rad']-p['turn_start_rad']),0.,1.)
    turn_cap=cruise+(p['turn_speed_mps']-cruise)*turning
    return np.minimum(distance_cap,turn_cap)


def live_command_limit(config):
    if config['simulation'].get('maneuver_speed_profile') is None:return .5
    validate_profile(config)
    return MAX_COMMAND_MPS


def observed_speed_limit(config):
    """Keep a bounded overshoot margin; never disable measured-speed checking."""
    if config['simulation'].get('maneuver_speed_profile') is None:return .7
    validate_profile(config)
    return config['simulation']['command_speed_cap_mps']+.2


def with_three_kph(config):
    import copy
    result=copy.deepcopy(config);sim=result['simulation']
    for key in ('parking_speed_cap_mps','parking_slowdown_distance_m','parking_speed_transition_m'):
        sim.pop(key,None)
    sim['command_speed_cap_mps']=MAX_COMMAND_MPS
    sim['maneuver_speed_profile']=dict(schema=SCHEMA,final_speed_mps=.25,
        final_distance_m=.8,transition_distance_m=2.2,turn_speed_mps=1.5/3.6,
        turn_start_rad=math.radians(10),turn_full_rad=math.radians(25))
    validate_profile(result)
    return result
