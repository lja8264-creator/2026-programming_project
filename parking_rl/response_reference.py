"""Offline response-candidate path feedback using only observed pose/velocity.

No simulator acceleration state, reward target, or collision truth is consulted.
The explicit path must already be supplied and separately validated.
"""
import math
import numpy as np
from .geometry import wrap,rotation
from .hierarchy import relative_pose
from .parallel_planner import PlannedParallelReference


def reference_observation(estimate, numeric):
    """Path follower geometry from its supplied estimate, without policy clipping.

    The frozen neural policy still receives the original bounded observation.
    An explicit path follower must not recover a distant pose from clipped x/y.
    No reward truth is read here.
    """
    result=np.asarray(numeric).astype(np.float64,copy=True)
    if not estimate.valid:raise ValueError('INVALID_REFERENCE_ESTIMATE')
    state=estimate.vehicle
    result[:2]=(estimate.goal[:2]-state.pose()[:2])@rotation(state.yaw)/12.
    angle=wrap(estimate.goal[2]-state.yaw)
    result[2:4]=[math.sin(angle),math.cos(angle)]
    return result


class ResponseReference(PlannedParallelReference):
    def __init__(self,vehicle,plan,*,speed,decision_dt,feedback,handoff=None):
        super().__init__(vehicle,plan,speed=speed,decision_dt=decision_dt)
        self.f=feedback;self.low_speed_time=0.
        self.handoff=handoff;self.terminal_settling=False
        if feedback.get('terminal_creep',False) and (handoff is None or not handoff.get('certificate',{}).get('accepted')):raise ValueError('Terminal creep requires a tested handoff bank')
        if feedback.get('progress_mode','heading') not in ('heading','position'):raise ValueError('Unknown reference progress mode')
        for key in ('stop_hold_s','heading_gain','cross_track_gain'):
            if not math.isfinite(feedback[key]) or feedback[key]<0:raise ValueError('Finite nonnegative feedback settings required')

    def remaining_distance(self,item,xy,heading):
        if self.f.get('progress_mode','heading')=='heading':return super().remaining_distance(item,xy,heading)
        k=item['curvature']
        if abs(k)<1e-9:return super().remaining_distance(item,xy,heading)
        endpoint=np.asarray(item['pose']);center=endpoint[:2]+np.array([-math.sin(endpoint[2]),math.cos(endpoint[2])])/k
        radial=np.asarray(xy)-center
        path_heading=math.atan2(radial[1],radial[0])+math.copysign(math.pi/2,k)
        return wrap(endpoint[2]-path_heading)/k*item['direction']

    def predict(self,obs,deterministic=True):
        velocity=float(obs[6])*self.c['max_speed']
        self.low_speed_time=self.low_speed_time+self.dt if abs(velocity)<self.stop_tolerance else 0.
        # This is an approach controller. Stop in the acknowledged gear and
        # let the frozen rear controller request any subsequent gear change.
        if self.index>=len(self.segments):
            if self.f.get('terminal_creep',False):
                pose=relative_pose(obs);target=np.asarray(self.handoff['local_pose']);error=pose-target
                lateral_limit=self.handoff['position_tolerance_m'];angle_limit=self.handoff['yaw_tolerance_rad']
                if abs(error[0])>.3 or abs(error[1])>lateral_limit or abs(wrap(error[2]))>angle_limit:
                    self.phase='terminal_needs_replan';return np.zeros(2,np.float32),None
                if abs(error[0])<=min(.03,lateral_limit*.75):self.terminal_settling=True
                if self.terminal_settling and abs(error[0])<=lateral_limit:
                    self.phase='done';return np.zeros(2,np.float32),None
                if self.terminal_settling:
                    if self.low_speed_time<1.:return np.zeros(2,np.float32),None
                    self.terminal_settling=False
                if not self.terminal_settling:
                    self.phase='terminal_creep';return np.array([0.,-math.copysign(.06,error[0])/self.c['max_speed']],np.float32),None
            self.phase='done';return np.zeros(2,np.float32),None
        item=self.segments[self.index]
        if self.phase in ('steer','brake') and self.low_speed_time+1e-9<self.f['stop_hold_s']:
            return np.array([math.atan(self.c['wheelbase']*item['curvature'])/self.c['max_steer'],0.],np.float32),None
        used_phase=self.phase;action,_=super().predict(obs,deterministic)
        if self.f.get('center_steer_on_brake',False) and (used_phase=='brake' or self.phase=='brake'):
            action[0]=0.
        if abs(action[1])<1e-9:return action,None
        pose=relative_pose(obs);endpoint=np.asarray(item['pose']);k=item['curvature']
        if abs(k)<1e-9:
            path_heading=endpoint[2]
            cross=float((pose[:2]-endpoint[:2])@np.array([-math.sin(path_heading),math.cos(path_heading)]))
        else:
            center=endpoint[:2]+np.array([-math.sin(endpoint[2]),math.cos(endpoint[2])])/k
            radial=pose[:2]-center;path_heading=math.atan2(radial[1],radial[0])+math.copysign(math.pi/2,k)
            cross=math.copysign(1.,k)*(1/abs(k)-float(np.linalg.norm(radial)))
        correction=item['direction']*self.f['heading_gain']*wrap(path_heading-pose[2])-self.f['cross_track_gain']*cross
        action[0]=float(np.clip(action[0]+correction/self.c['max_steer'],-1.,1.))
        return action,None
