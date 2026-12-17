"""Fixed v1 observation contract shared by truth and estimated inputs."""
from dataclasses import dataclass
import math
import numpy as np
from .geometry import wrap, rotation, ray_distances,paint_ray_distances,segment_ray_distances

SCHEMA='rear_axle_v1_29'
NAMES=['goal_x/12','goal_y/12','sin_yaw','cos_yaw','width/6','depth/10',
       'speed/max','steer/max','gear']+[f'ray_{i}/12' for i in range(16)]+[
       'target_valid','age/5','position_sigma/1','yaw_sigma/0.5']


def observation_contract(config):
    schema=SCHEMA;names=list(NAMES)
    if config.get('observation',{}).get('paint_rays',False):
        schema='rear_axle_paint_v2_45';names+=[f'paint_ray_{i}/12' for i in range(16)]
    if config.get('observation',{}).get('goal_frame_features',False):
        schema+='__goal_frame_v1';names+=['ego_goal_x/12','ego_goal_y/12','ego_goal_yaw/pi','initial_approach_side']
    if config.get('observation',{}).get('control_history',False):
        schema+='__control_history_v1';names+=['last_target_steer/max','last_target_speed/max','stopped_time/5']
    if config.get('observation',{}).get('drivable_rays',False):
        schema+='__drivable_rays_v1';names+=[f'drivable_ray_{i}/12' for i in range(16)]
    if config.get('observation',{}).get('target_entrance',False):
        schema+='__target_entrance_v1';names+=['target_entrance_goal_x','target_entrance_goal_y']
    if config.get('observation',{}).get('forward_entry',False):
        schema+='__forward_entry_v1'
        names+=['entry_required','entry_remaining/12','entry_heading_sin','entry_heading_cos']
    return schema,names


@dataclass
class Estimate:
    goal: np.ndarray
    width: float
    depth: float
    vehicle: object
    obstacles: list
    valid: bool = True
    age: float = 0.
    position_sigma: float = 0.
    yaw_sigma: float = 0.
    visible: bool = True
    paint_polygons: object = None
    drivable_segments: object = None
    target_entrance: object = None


def target_entrance(bay):
    """Map-defined entrance direction in the target's own coordinate frame."""
    from .geometry import box
    polygon=box(bay);edge=int(bay.get('entrance_edge',3))
    vector=((polygon[edge]+polygon[(edge+1)%4])/2-np.array([bay['x'],bay['y']]))@rotation(bay['yaw'])
    length=np.linalg.norm(vector)
    if not np.isfinite(length) or length<1e-6:raise ValueError('Invalid mapped target entrance')
    return vector/length


def goal_frame_features(numeric):
    """Pure transformation of the already observable first nine scalars."""
    raw=np.asarray(numeric[:9],np.float32);difference=math.atan2(float(raw[2]),float(raw[3]))
    xy=-(np.asarray(raw[:2],float)*12.)@rotation(difference)
    return np.array([xy[0]/12.,xy[1]/12.,-difference/math.pi],np.float32)


def encode(estimate, vehicle_config, bounds,control_history=None,goal_frame_side=None):
    """Same deterministic SI scaling at training and inference; never reads truth."""
    e=estimate;s=e.vehicle
    local=(e.goal[:2]-s.pose()[:2])@rotation(s.yaw)
    a=wrap(e.goal[2]-s.yaw)
    rays=ray_distances(s.pose(),e.obstacles,bounds)
    values=[local[0]/12,local[1]/12,math.sin(a),math.cos(a),e.width/6,e.depth/10,
            s.speed/vehicle_config['max_speed'],s.steer/vehicle_config['max_steer'],s.gear,
            *(rays/12),float(e.valid),e.age/5,e.position_sigma,e.yaw_sigma/.5]
    if e.paint_polygons is not None:values.extend(paint_ray_distances(s.pose(),e.paint_polygons)/12)
    if goal_frame_side is not None:values.extend([*goal_frame_features(values),goal_frame_side])
    if control_history is not None:values.extend(control_history)
    if e.drivable_segments is not None:values.extend(segment_ray_distances(s.pose(),e.drivable_segments)/12.)
    if e.target_entrance is not None:values.extend(e.target_entrance)
    return np.clip(values,-1.,1.).astype(np.float32)


class TruthProvider:
    def reset(self, env): pass
    def read(self, env):
        paint=env.observed_paint.copy() if env.config.get('observation',{}).get('paint_rays',False) else None
        drivable=env.drivable.segments.copy() if env.config.get('observation',{}).get('drivable_rays',False) else None
        entrance=target_entrance(env.bay) if env.config.get('observation',{}).get('target_entrance',False) else None
        return Estimate(env.goal.copy(),env.bay['width'],env.bay['depth'],env.state,env.obstacles,paint_polygons=paint,drivable_segments=drivable,target_entrance=entrance)


class NoisyProvider:
    """Synthetic error study only; reward truth never enters encode().

    Stores world targets through dropout, computes their relative position from
    the supplied delayed ego estimate. No visibility-to-validity shortcut.
    """
    def reset(self, env):
        self.c=env.config['perception'];self.history=[];self.pending=[]
        self.bias=env.np_random.normal(0,self.c['bias_std'],3);self.bias[2]*=.3
        self.last=None;self.last_stamp=0.;self.next_capture=0.
        self.measured_obstacles=[];self.size=(0.,0.)
        self.want_paint=env.config.get('observation',{}).get('paint_rays',False)
        self.measured_paint=[] if self.want_paint else None
        self.want_drivable=env.config.get('observation',{}).get('drivable_rays',False)
        self.measured_drivable=[] if self.want_drivable else None
        self.target_entrance=target_entrance(env.bay) if env.config.get('observation',{}).get('target_entrance',False) else None

    def read(self, env):
        import copy
        c=self.c;now=env.elapsed
        self.history.append((now,copy.copy(env.state)))
        self.history=self.history[-1000:]
        if now+1e-9>=self.next_capture:
            self.next_capture=now+c['observe_period']
            if env.np_random.random()>=c['dropout']:
                noise=env.np_random.normal(0,[c['position_std'],c['position_std'],c['yaw_std']])
                measured_obstacles=[p.copy()+env.np_random.normal(0,c['position_std'],2) for p in env.obstacles]
                size=np.maximum(.1,np.array([env.bay['width'],env.bay['depth']])+env.np_random.normal(0,c['position_std'],2))
                paint=None
                if self.want_paint:
                    paint=env.observed_paint.copy()+self.bias[None,None,:2]+env.np_random.normal(0,c['position_std'],(len(env.observed_paint),1,2))
                drivable=None
                if self.want_drivable:
                    drivable=env.drivable.segments.copy()+self.bias[None,None,:2]+env.np_random.normal(0,c['position_std'],(len(env.drivable.segments),1,2))
                self.pending.append((now+c['delay_s'],now,env.goal.copy()+self.bias+noise,measured_obstacles,size,paint,drivable))
        visible=False
        while self.pending and self.pending[0][0]<=now+1e-9:
            _,self.last_stamp,self.last,self.measured_obstacles,self.size,self.measured_paint,self.measured_drivable=self.pending.pop(0);visible=True
        age=max(0.,now-self.last_stamp)
        # A placeholder is invalid and triggers stop; it is never the hidden true target.
        goal=np.zeros(3) if self.last is None else self.last.copy()
        delayed=[s for stamp,s in self.history if stamp<=now-c['delay_s']+1e-9]
        vehicle=delayed[-1] if delayed else self.history[0][1]
        sigma=math.hypot(c['position_std'],c['bias_std'])+age*c['uncertainty_growth']
        valid=self.last is not None and age<=c['memory_ttl'] and sigma<.5
        return Estimate(goal,float(self.size[0]),float(self.size[1]),vehicle,self.measured_obstacles,
                        valid,age,sigma,c['yaw_std']+age*.01,visible,self.measured_paint,self.measured_drivable,self.target_entrance)


class TrackedProvider:
    """Real memory input. Context only needs elapsed, state, c; no reward truth."""
    def __init__(self, memory, target_id, obstacle_reader, vacancy_reader,paint_reader=None,drivable_reader=None):
        self.memory=memory;self.target_id=target_id
        self.obstacle_reader=obstacle_reader;self.vacancy_reader=vacancy_reader
        self.paint_reader=paint_reader
        self.drivable_reader=drivable_reader

    def reset(self, context): pass

    def read(self, context):
        result=self.memory.estimate(self.target_id,context.elapsed,context.state.pose())
        z=result['mean'];goal=z[:3].copy()
        goal[:2]-=rotation(goal[2])@np.array([(context.c['front']-context.c['rear'])/2,0.])
        obstacles,space_valid=self.obstacle_reader(context.elapsed)
        vacancy_valid=self.vacancy_reader(self.target_id,context.elapsed)
        valid=result['valid'] and space_valid and vacancy_valid
        paint=None
        drivable=None
        if getattr(context,'config',{}).get('observation',{}).get('paint_rays',False):
            if self.paint_reader is None:raise ValueError('45-input tracking requires an explicit timestamped paint reader')
            paint,paint_valid=self.paint_reader(context.elapsed)
            if paint is None:paint=[];paint_valid=False
            valid=valid and paint_valid
        if getattr(context,'config',{}).get('observation',{}).get('drivable_rays',False):
            if self.drivable_reader is None:raise ValueError('Drivable-ray policy requires an explicit timestamped map-boundary reader')
            drivable,boundary_valid=self.drivable_reader(context.elapsed)
            if drivable is None:drivable=[];boundary_valid=False
            valid=valid and boundary_valid
        entrance=None
        if getattr(context,'config',{}).get('observation',{}).get('target_entrance',False):
            bay=next((b for b in context.config['layout']['bays'] if b['id']==self.target_id),None)
            if bay is None:raise ValueError('Target entrance requires selected target map metadata')
            entrance=target_entrance(bay)
        return Estimate(goal,float(z[4]),float(z[3]),context.state,obstacles,valid,result['age'],
                        float(np.sqrt(np.diag(result['covariance'])[:2].max())),
                        float(np.sqrt(result['covariance'][2,2])),result['age']<.2,paint,drivable,entrance)
