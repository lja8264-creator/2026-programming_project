"""Keep the chosen avoidance entry and splice its checked return after a blocker."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from morai_common.collision import trajectory_collision_obstacles
from morai_navigation.committed_reference import route_xy,reference_packet,decode_reference
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lane_change_transition import transition_length
from morai_navigation.lattice_core import projection,vehicle_samples
from morai_navigation.lattice_inspection import resample_curve
from morai_navigation.turn_connector import bounded_curvature
from .geometry import Line
from .connector import crop_committed


def checked_continuation(route,data,pose,objects,road,cfg,immutable_end,now,generation):
    """Do not hand off a smooth prefix into an untrackable original tail."""
    dense,yaw,arc=resample_curve(data['xy'],cfg.step)
    limit=min(cfg.max_curvature,cfg.route_curvature_limit)
    already_ok=bool(bounded_curvature(dense,yaw,limit) and road.contains(vehicle_samples(dense,yaw,cfg,0.),yaw))
    core=LocalRouteSelector(dense,road,cfg)
    fixed=float(np.linalg.norm(np.diff(np.asarray(data['prefix'])[:immutable_end+1],axis=0),axis=1).sum())
    weight=np.clip(np.minimum(arc-fixed,arc[-1]-arc)/8.,0.,1.)
    weight=weight**3*(10.-15.*weight+6.*weight**2)
    for sigma in (4.5,3.,2.):
        smooth=gaussian_filter1d(dense,sigma/cfg.step,axis=0,mode='nearest',truncate=3.)
        trial=dense+(smooth-dense)*weight[:,None]
        if np.max(np.linalg.norm(trial-dense,axis=1))>1.5:continue
        trial[0]=dense[0];trial[-1]=dense[-1]
        try:trial,angles,_=resample_curve(trial,cfg.step)
        except ValueError:continue
        trial[-1]=dense[-1]
        if not bounded_curvature(trial,angles,limit):continue
        proof=crop_committed(dict(xy=trial,yaw=angles,global_follow=True),pose)
        if not core.validate(proof,pose,objects)[0]:continue
        original=route_xy(route)
        raw=reference_packet(route,trial,float(np.linalg.norm(np.diff(original,axis=0),axis=1).sum()),
            generation,'avoidance:obstacle_end',data['links'],now)
        return dict(raw=raw,data=decode_reference(raw,route,road,cfg,now),continuation_conditioned=True)
    if already_ok:return None
    raise ValueError('WAIT_TRACKABLE_REFERENCE_CONTINUATION')


def build_obstacle_end_reference(route,selected,pose,objects,road,cfg,now,generation,*,active=None):
    original=route_xy(route) if active is None else active['xy']
    line=Line(original)
    station,lateral,heading,_=projection(original,pose)
    core=LocalRouteSelector(original,road,cfg)
    horizon=min(line.length-station,max(100.,abs(pose[3])*8.))
    window=core.global_window(station,horizon)
    hits=trajectory_collision_obstacles(window['xy'],window['yaw'],objects,cfg,pose[3])
    intervals=[]
    for obj,hit in zip(objects,hits):
        if not hit:continue
        at=line.project(obj['center'],previous=station,forward=horizon+10.)
        direction=np.array([math.cos(at.heading),math.sin(at.heading)])
        poly=obj.get('polygon')
        radius=(float(np.max(abs((np.asarray(poly)-obj['center'][:2])@direction)))
            if poly is not None else float(np.linalg.norm(obj['size'][:2]))/2)
        pad=max(0.,float(obj.get('extra_padding',0.)))
        intervals.append((at.station-radius-pad,at.station+radius+pad,obj))
    if not intervals:raise ValueError('WAIT_OBSERVED_ROUTE_BLOCKER')
    # Adjacent fragments of one obstruction form an encounter. A separate
    # distant car must not postpone this return to the end of the whole scan.
    intervals.sort(key=lambda x:x[0]);encounter=[intervals[0]];end=intervals[0][1]
    encounter_gap=max(1.,abs(float(pose[3]))*2.0) if abs(float(pose[3]))>12. else 1.
    for item in intervals[1:]:
        if item[0]>end+encounter_gap:break
        encounter.append(item);end=max(end,item[1])
    pass_station=end+cfg.rear+cfg.margin+2.8
    path=crop_committed(selected,pose)
    stations=[];previous=station
    for xy,yaw in zip(path['xy'],path['yaw']):
        at=line.project(xy,previous=previous,forward=12.,heading=float(yaw),unique=True)
        stations.append(at.station);previous=at.station
    anchors=[i for i,s in enumerate(stations)if i>=2 and s>=pass_station]
    if not anchors:raise ValueError('WAIT_OBSTACLE_END_IN_SELECTED_PATH')
    errors=[]
    # Try the earliest body-clear location first. Small later alternatives
    # handle a tight entry still settling at that location.
    anchor_indices=[]
    for i in anchors:
        if not anchor_indices or stations[i]>=stations[anchor_indices[-1]]+2.:
            anchor_indices.append(i)
        if len(anchor_indices)>=12:break
    for i in anchor_indices:
        anchor=np.r_[path['xy'][i],path['yaw'][i],pose[3]]
        at,lat,angle,_=projection(original,anchor)
        preferred=transition_length(pose[3],lat,cfg.transition)
        core.pass_station=pass_station
        join=None
        for window_length in dict.fromkeys((preferred+10.,max(35.,preferred+10.),preferred+2.)):
            length=min(line.length-at,window_length)
            if length<preferred+1.:errors.append('WAIT_RETURN_SPACE');continue
            reference=core.global_window(at,length)
            samples=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(reference['xy'],axis=0),axis=1))]
            ref=dict(samples=samples,xy=reference['xy'],yaw=reference['yaw'],horizon_m=length)
            # This becomes the active global reference, so certify it with
            # the same configured body margin as all global-reference updates.
            # Ordinary local-return paths retain their separate extra 0.5m
            # tracking allowance; do not apply that extra allowance to a
            # previously selected narrow but body-clear avoidance corridor.
            def validate_global_join(path,current,occupied):
                return core.validate(dict(path,swept_rejoin=False),current,occupied)
            trial,audit=core.swept_rejoin(anchor,objects,at,ref,lat,angle,validate=validate_global_join)
            if trial is not None:join=trial;break
            errors.extend(audit.get('failures',[]))
        if join is None:continue
        # End the new prefix on the original line shortly after its return;
        # the original remaining route/waypoint order is retained verbatim.
        finish=len(join['xy'])-1;resume=None
        for j,xy in enumerate(join['xy']):
            target=line.project(xy,previous=at,forward=length+2.,unique=True)
            if target.station>=join['rejoin_end_station']+.5 and target.distance<=1e-4:
                finish=j;resume=target.station;break
        if resume is None:resume=at+length
        prefix=np.r_[path['xy'][:i],join['xy'][:finish+1]]
        prefix[-1]=line.at(resume)[:2]
        yaw=np.unwrap(np.arctan2(np.gradient(prefix[:,1]),np.gradient(prefix[:,0])))
        proof=crop_committed(dict(xy=prefix,yaw=yaw,global_follow=True),pose)
        valid,reason=core.validate(proof,pose,objects)
        if not valid:errors.append(reason);continue
        # Keep the mission stamp/digest but never append the discarded ramp route.
        packet_end=resume
        links=list(route.link_ids)
        if active is not None:
            tail=original[line.arc>resume+1.e-5]
            prefix=np.r_[prefix,tail]
            packet_end=Line(route_xy(route)).length
            links=active['links']
        raw=reference_packet(route,prefix,packet_end,generation,'avoidance:obstacle_end',links,now)
        try:data=decode_reference(raw,route,road,cfg,now)
        except ValueError as error:errors.append(str(error));continue
        try:conditioned=checked_continuation(route,data,pose,objects,road,cfg,i,now,generation)
        except ValueError as error:errors.append(str(error));continue
        if conditioned is not None:raw=conditioned['raw'];data=conditioned['data']
        return dict(raw=raw,data=data,lane='OBSTACLE_END_REJOIN',
            continuation_conditioned=conditioned is not None,
            blocker_ids=[item[2].get('id')for item in encounter],obstacle_end_station_m=end,
            body_clear_station_m=pass_station,rejoin_start_station_m=at,
            rejoin_end_station_m=join['rejoin_end_station'],resume_station_m=float(resume if active is not None else data['resume_station']))
    raise ValueError('NO_CHECKED_OBSTACLE_END_REJOIN: '+','.join(sorted(set(errors))))
