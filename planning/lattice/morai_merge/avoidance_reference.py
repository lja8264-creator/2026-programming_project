"""Destination-preserving reference after an ordinary avoidance lane change."""
import math
import numpy as np
from morai_navigation.planner_core import Planner,wrap
from morai_navigation.committed_reference import reference_packet,decode_reference,route_xy
from morai_navigation.avoidance_lane import completed_lane_change
from morai_navigation.lattice_inspection import resample_curve
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.route_regularization import regularize_route
from .connector import crop_committed


class AvoidanceRouter:
    """Used only by the reference worker; never publishes a route/command."""
    def __init__(self,map_path):self.map_path=map_path;self.planner=None

    def from_mainline(self,route,section,pose,objects,road,cfg,now,generation,road_map,policy):
        """Solve from the occupied mainline link, including downstream links."""
        import copy
        from .geometry import Line
        from .gap import MergeAdvisor
        if self.planner is None:self.planner=Planner(self.map_path/'link_set.json')
        distance,lane,*_=self.planner.match(pose[:2],pose[2])
        if distance > .9 or lane == section.ramp_link or lane not in road.allowed_links:
            raise ValueError('WAIT_MAINLINE_MAP_MATCH')
        result=self.build(route,lane,pose,objects,road,cfg,now,generation,
                          merge_key='mainline:'+section.key)
        data=result['data']
        line=Line(data['xy'])
        # sections() records rejection diagnostics. Keep them worker-local.
        graph=copy.copy(road_map)
        graph.rejections=[]
        result['advisor']=MergeAdvisor(line,graph.sections(line,data['links']),policy)
        return result

    def build(self,route,lane,pose,objects,road,cfg,now,generation,*,merge_key=None):
        if self.planner is None:self.planner=Planner(self.map_path/'link_set.json')
        original=route_xy(route)
        delta=original[-1]-original[-2];goal_yaw=math.atan2(delta[1],delta[0])
        hold_distance=min(60.,max(0.,float(np.linalg.norm(original[-1]-pose[:2]))
            -2*self.planner.lane_change_length-10.))
        xy,links=self.planner.route(pose,[*original[-1],goal_yaw],start_link=lane,
            min_lane_change_distance=hold_distance,lane_change_penalty_m=30.)
        if not set(links)<=road.allowed_links:raise ValueError('AVOIDANCE_REFERENCE_UNPERMITTED_LINK')
        xy,_=regularize_route(xy,road,cfg,sigma_m=6.)
        xy,yaw,s=resample_curve(xy,.5)
        if s[-1]<10.:raise ValueError('AVOIDANCE_REFERENCE_TOO_SHORT')
        # Fade the small residual tracking error into the new lane, without
        # jumping the reference sideways at handoff.
        length=min(20.,s[-1]);u=np.clip(s/length,0.,1.)
        fade=1-10*u**3+15*u**4-6*u**5
        slope=math.tan(float(wrap(pose[2]-yaw[0])))
        side=np.array([-math.sin(yaw[0]),math.cos(yaw[0])])
        xy=xy+fade[:,None]*(pose[:2]-xy[0])+side[None,:]*(slope*length*(u-6*u**3+8*u**4-3*u**5))[:,None]
        xy[0]=pose[:2];xy[-1]=original[-1]
        xy,yaw,_=resample_curve(xy,.5);xy[-1]=original[-1]
        raw=reference_packet(route,xy,float(np.linalg.norm(np.diff(original,axis=0),axis=1).sum()),
            generation,merge_key or 'avoidance:'+lane,links,now)
        data=decode_reference(raw,route,road,cfg,now)
        validate_reference(data,pose,objects,road,cfg)
        return dict(raw=raw,data=data,lane=lane)


def validate_reference(data,pose,objects,road,cfg):
    xy=data['xy'];yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    path=crop_committed(dict(xy=xy,yaw=yaw,global_follow=True),pose)
    if path is None:raise ValueError('AVOIDANCE_REFERENCE_ENTRY')
    # Execution inspects the normal forward window again on each fresh scan.
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path['xy'],axis=0),axis=1))]
    end=min(len(arc),max(3,int(np.searchsorted(arc,max(35.,abs(pose[3])*8.)))+1))
    path=dict(path,xy=path['xy'][:end],yaw=path['yaw'][:end])
    valid,reason=LocalRouteSelector(data['xy'],road,cfg).validate(path,pose,objects)
    if not valid:raise ValueError('AVOIDANCE_REFERENCE_RECHECK: '+reason)
