"""Sample stopped rear-axle poses in configured parking aisles, not inside bays."""
import math
import numpy as np
from .geometry import box,contained,intersects,rotation,wrap
from .model import State,footprint


def apply_start_profile(config,profile):
    """Apply explicit per-bay ranges consistently in collection and PPO."""
    config['simulation']['aisle_start'].update(profile.get('aisle_start',{}))
    config['simulation'].update(profile.get('simulation',{}))
    rules=profile.get('bay_start_rules',{})
    known={b['id'] for b in config['layout']['bays']}
    if set(rules)-known:raise ValueError('Unknown bay in start profile')
    for bay in config['layout']['bays']:
        if bay['id'] in rules:bay.setdefault('start_rules',{}).update(rules[bay['id']])
    return config


def entrance(bay):
    if 'polygon' in bay and 'entrance_edge' in bay:
        p=np.asarray(bay['polygon'],float);i=int(bay['entrance_edge'])
        if i not in range(len(p)):raise ValueError('Invalid entrance edge')
        return (p[i]+p[(i+1)%len(p)])/2
    return np.array([bay['x'],bay['y']])+rotation(bay['yaw'])@np.array([bay['depth']/2,0.])


def select_approach(rng,bay,config):
    """Choose once per episode so rejection sampling cannot change its mode."""
    choices=config['simulation'].get('aisle_start',{}).get('approach_choices')
    if choices is None:return
    if not choices:raise ValueError('Empty approach choices')
    weights=np.asarray([p['weight'] for p in choices],float)
    if not np.isfinite(weights).all() or np.any(weights<=0):raise ValueError('Invalid approach weights')
    selected=choices[int(rng.choice(len(choices),p=weights/weights.sum()))]
    rules=selected['rules']
    if rules.get('heading_mode') not in ('toward_bay','goal_offset','aisle','aisle_reverse','legacy'):
        raise ValueError('Unknown selected approach heading mode')
    bay.setdefault('start_rules',{}).update(rules)


def valid_aisle_start(state, config):
    layout=config['layout'];sampling=config['simulation'].get('aisle_start',{})
    regions=layout.get('aisle_polygons',[])
    if not regions:raise ValueError('Aisle starts require configured aisle polygons')
    body=footprint(state,config['vehicle']);clearance=float(sampling.get('clearance',.1))
    if not any(contained(body,{'polygon':region},clearance) for region in regions):return False
    excluded=layout.get('aisle_exclusions',[])
    if any(intersects(body,np.asarray(p,float),clearance) for p in excluded):return False
    # Also exclude exact current RViz polygons, not just the older trace registry.
    if any(intersects(body,box(bay),clearance) for bay in layout.get('reference_bays',layout['bays'])):return False
    return True


def start_distances(state,bay,vehicle):
    """Rear-axle goal distance and whole-body gap along the bay entrance normal.

    The latter is a signed projection onto the bay forward axis, not a claim
    about free-space reachability or camera range.
    """
    turn=rotation(bay['yaw'])
    goal=np.array([bay['x'],bay['y']])-turn@np.array([(vehicle['front']-vehicle['rear'])/2,0.])
    gap=float(((footprint(state,vehicle)-entrance(bay))@turn)[:,0].min())
    if bay.get('parking_style')=='parallel':
        side=float(bay.get('road_side',1.))
        gap=float((side*((footprint(state,vehicle)-[bay['x'],bay['y']])@turn)[:,1]).min()-bay['width']/2)
    return float(np.linalg.norm(state.pose()[:2]-goal)),gap


def valid_start_distance(state,bay,config):
    sampling=config['simulation'].get('aisle_start',{})|bay.get('start_rules',{})
    limits=sampling.get('goal_distance_m',[0.,float('inf')])
    gap=float(sampling.get('min_entrance_body_gap_m',-float('inf')))
    if len(limits)!=2 or not 0<=limits[0]<limits[1] or math.isnan(gap):
        raise ValueError('Invalid start distance limits')
    distance,actual_gap=start_distances(state,bay,config['vehicle'])
    return limits[0]<=distance<=limits[1] and actual_gap>=gap


def sample_aisle_start(rng, bay, config):
    sampling=config['simulation'].get('aisle_start',{})|bay.get('start_rules',{})
    if bay.get('parking_style')=='parallel':
        forward=sampling.get('forward_offset_m',[9.,10.8]);road=sampling.get('road_offset_m',[2.6,3.])
        if not 0<forward[0]<forward[1] or not 0<road[0]<road[1]:raise ValueError('Invalid parallel start range')
        turn=rotation(bay['yaw']);goal=np.array([bay['x'],bay['y']])-turn@np.array([(config['vehicle']['front']-config['vehicle']['rear'])/2,0.])
        xy=goal+turn@np.array([rng.uniform(*forward),bay.get('road_side',1.)*rng.uniform(*road)])
        jitter=float(sampling.get('heading_jitter_rad',0.))
        gear=int(rng.choice([-1,1])) if sampling.get('random_gear',True) else -1
        return State(float(xy[0]),float(xy[1]),wrap(bay['yaw']+rng.uniform(-jitter,jitter)),gear=gear)
    distance=sampling.get('stand_off_m',[1.2,4.5]);lateral=sampling.get('lateral_offset_m',[-6.,6.])
    jitter=float(sampling.get('heading_jitter_rad',math.radians(20)))
    if len(distance)!=2 or len(lateral)!=2 or not 0<=distance[0]<distance[1] or not lateral[0]<lateral[1] or not 0<=jitter<math.pi/2:
        raise ValueError('Invalid aisle sampling range')
    local=np.array([rng.uniform(*distance),rng.uniform(*lateral)])
    xy=entrance(bay)+rotation(bay['yaw'])@local
    heading_mode=sampling.get('heading_mode','legacy')
    if heading_mode=='goal_offset':
        intervals=sampling.get('heading_offsets_rad')
        if not intervals or any(len(v)!=2 or not all(math.isfinite(x) for x in v) or not -math.pi<=v[0]<=v[1]<=math.pi for v in intervals):
            raise ValueError('Need finite heading offset intervals within [-pi,pi]')
        limits=intervals[int(rng.integers(len(intervals)))];heading=bay['yaw']+rng.uniform(*limits)
    elif heading_mode=='toward_bay':
        goal=np.array([bay['x'],bay['y']])-rotation(bay['yaw'])@np.array([(config['vehicle']['front']-config['vehicle']['rear'])/2,0.])
        direction=goal-xy;heading=math.atan2(direction[1],direction[0])
    elif heading_mode in ('aisle','aisle_reverse'):
        if 'aisle_heading' not in bay:raise ValueError('Full approach requires an explicitly configured aisle heading')
        heading=float(bay['aisle_heading'])+(math.pi if heading_mode=='aisle_reverse' else 0.)
    elif heading_mode=='legacy':
        heading=float(bay.get('aisle_heading',bay['yaw']+math.pi/2))
        if sampling.get('both_directions',True) and rng.random()<.5:heading+=math.pi
        blend=float(sampling.get('heading_blend',1.))
        if not 0<=blend<=1:raise ValueError('heading_blend must be in [0,1]')
        if blend!=1.:heading=bay['yaw']+blend*wrap(heading-bay['yaw'])
    else:raise ValueError('Unknown aisle heading mode')
    gear=int(rng.choice([-1,1])) if sampling.get('random_gear',True) else int(config['simulation'].get('initial_gear',1))
    return State(float(xy[0]),float(xy[1]),wrap(heading+rng.uniform(-jitter,jitter)),gear=gear)
