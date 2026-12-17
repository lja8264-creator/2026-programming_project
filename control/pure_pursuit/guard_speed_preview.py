"""Anticipate measured-motion braking envelopes before entering a bend.

This is a speed planner, not a replacement for the independent live guardian.
It samples the constant-curvature envelopes that the guardian may encounter
while following the already validated path, then propagates their speed limits
backwards. All distances, vehicle dimensions and braking parameters retain the
same meaning as morai_common.safety.braking_envelope.
"""
from dataclasses import dataclass
import math
import time

import numpy as np
from morai_common.safety import arrival_times,braking_envelope
from morai_common.continuous_collision import prepare_static_obstacles
from .pursuit_geometry import pursuit_geometry


@dataclass(frozen=True)
class GuardPreviewSettings:
    reaction_s: float=.35
    deceleration_mps2: float=2.
    clearance_m: float=1.5
    max_samples: int=6
    near_samples_m: tuple=()
    controller_rollout: bool=False
    planning_deceleration_mps2: float | None=None
    controller_rollout_full_horizon: bool=False

    @property
    def planning_deceleration(self):
        """Nominal speed-response model, separate from emergency braking."""
        return self.deceleration_mps2 if self.planning_deceleration_mps2 is None else self.planning_deceleration_mps2

    def validate(self):
        if (not all(math.isfinite(v) and v>0 for v in (self.reaction_s,self.deceleration_mps2,self.clearance_m))
                or not isinstance(self.max_samples,int) or isinstance(self.max_samples,bool) or not 4<=self.max_samples<=6):
            raise ValueError('Invalid guard speed preview settings')
        if (not isinstance(self.near_samples_m,tuple) or len(self.near_samples_m)>2
                or any(isinstance(v,bool) or not isinstance(v,(int,float,np.integer,np.floating))
                       or not math.isfinite(v) or not 0<=v<=100. for v in self.near_samples_m)):
            raise ValueError('Expected at most two finite near sample stations in 0..100m')
        if not isinstance(self.controller_rollout,bool):raise ValueError('Controller rollout must be boolean')
        if not isinstance(self.controller_rollout_full_horizon,bool):raise ValueError('Full horizon rollout must be boolean')
        planning=self.planning_deceleration_mps2
        if (planning is not None and (not isinstance(planning,(int,float,np.integer,np.floating))
                or isinstance(planning,(bool,np.bool_)) or not math.isfinite(planning)
                or not 0<planning<=self.deceleration_mps2)):
            raise ValueError('Planning deceleration must be positive and no greater than emergency deceleration')


def _controller_rollouts(xy,arc,curvature,progress,pose,stations,settings,held,bias,max_steps=256):
    """Bounded constant-speed bicycle hypotheses starting at the actual pose.

    This supplements ideal-on-path samples; it does not certify tracking or
    replace the live measured-motion guardian. Endpoint/target/step exhaustion
    leaves the original preview intact rather than inventing future motion.
    """
    if settings is None:return [],['SHARED_CONTROLLER_UNAVAILABLE']
    if held is None:return [],['INITIAL_STEERING_UNAVAILABLE']
    speed=max(0.,float(pose[3]))
    if speed<.3:return [],['LOW_SPEED']
    if not stations:return [],[]
    delta=np.diff(xy,axis=0);lengths=np.diff(arc);results=[];skipped=[]
    for offset in dict.fromkeys((0.,float(bias))):
        current=np.array(pose,float,copy=True);at=float(progress);travel=0.;elapsed=0.;steps=0
        steer=math.atan(held*settings.wheelbase)/settings.max_steer_rad
        applied=float(held+offset)
        for station in stations:
            reason=None
            while travel<station-1e-9:
                if steps>=max_steps:reason='STEP_BUDGET';break
                if arc[-1]-at<.65 and np.linalg.norm(xy[-1]-current[:2])<.8:
                    reason='CONTROLLER_ENDPOINT';break
                geometry=pursuit_geometry(xy,arc,curvature,at,current,settings,
                    **({"current_curvature":math.tan(steer*settings.max_steer_rad)/settings.wheelbase} if settings.control_prediction_s else {}))
                if not geometry.trackable:reason='CONTROLLER_TARGET_UNTRACKABLE';break
                dt=min(.05,.1/speed,(station-travel)/speed)
                steer=float(np.clip(geometry.desired_steer,
                    steer-settings.steering_rate_per_second*dt,steer+settings.steering_rate_per_second*dt))
                physical=math.tan(settings.max_steer_rad*settings.command_limit)/settings.wheelbase
                applied=float(np.clip(math.tan(steer*settings.max_steer_rad)/settings.wheelbase+offset,-physical,physical))
                distance=speed*dt;heading=float(current[2]);c,s=math.cos(heading),math.sin(heading)
                local=(np.array([distance,0.]) if abs(applied)<1e-9 else
                    np.array([math.sin(applied*distance)/applied,(1.-math.cos(applied*distance))/applied]))
                current[:2]+=np.array([[c,-s],[s,c]])@local;current[2]+=applied*distance
                travel+=distance;elapsed+=dt;steps+=1
                # Keep the current route branch; a nearby self-crossing must
                # not jump progress to a distant later segment.
                eligible=np.flatnonzero((arc[1:]>=at)&(arc[:-1]<=at+2.))
                if not len(eligible):reason='CONTROLLER_ENDPOINT';break
                fraction=np.clip(np.sum((current[:2]-xy[eligible])*delta[eligible],axis=1)/lengths[eligible]**2,0.,1.)
                projected=xy[eligible]+fraction[:,None]*delta[eligible]
                chosen=int(np.argmin(np.linalg.norm(projected-current[:2],axis=1)));index=eligible[chosen]
                at=max(at,float(arc[index]+fraction[chosen]*lengths[index]))
            if reason is not None:
                skipped.append(reason);break
            if arc[-1]-at<.65 and np.linalg.norm(xy[-1]-current[:2])<.8:
                skipped.append('CONTROLLER_ENDPOINT');break
            results.append(dict(station_m=float(station),arrival_s=elapsed,pose=current.copy(),
                curvature=applied,curvature_bias=offset,steps=steps))
    return results,list(dict.fromkeys(skipped))


def _forecast(objects,seconds):
    """Advance decoded-at-now occupancy, preserving motion uncertainty."""
    if seconds<=0:return objects
    result=[]
    for obj in objects:
        velocity=np.asarray(obj.get('velocity',[0.,0.]),float)[:2]
        center=np.array(obj['center'],float,copy=True);center[:2]+=velocity*seconds
        growth=max(0.,float(obj.get('velocity_uncertainty',0.)))
        growth+=abs(float(obj.get('turn_rate',0.)))*float(np.linalg.norm(np.asarray(obj['size'])[:2]))/2
        if not np.any(velocity!=0.) and growth==0.:
            result.append(obj);continue
        predicted=dict(obj,center=center,extra_padding=float(obj.get('extra_padding',0.))+seconds*growth)
        if obj.get('polygon') is not None:predicted['polygon']=np.asarray(obj['polygon'])+velocity*seconds
        # The forecast cannot erase a currently occupied location merely
        # because a moving-away estimate says it will be clear later.
        if np.linalg.norm(velocity)>1e-9:result.append(obj)
        result.append(predicted)
    return result


def guard_speed_preview(xy,yaw,pose,objects,envelope,requested_mps,sensor_age,settings=None,*,measured_curvature=None,
                        pursuit_settings=None,commanded_curvature=None):
    """Return an entry speed limit in m/s plus JSON-safe sampled evidence.

    ``objects`` must already be decoded into the path's world frame at now.
    The caller still owns freshness, road, collision and curvature validation.
    Sampling is bounded and approximate; the live measured-motion guardian
    remains authoritative, including when a forecast cannot anticipate a stop.
    If supplied, ``measured_curvature`` must be fresh, map-matched guardian
    feedback. Its difference from the current nominal curve is retained as a
    second possible future arc; it can tighten but never relax nominal limits.
    """
    started=time.perf_counter();settings=settings or GuardPreviewSettings();settings.validate()
    xy=np.asarray(xy,float);yaw=np.unwrap(np.asarray(yaw,float));pose=np.asarray(pose,float)
    if (xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or yaw.shape!=(len(xy),) or pose.shape!=(4,)
            or not np.isfinite(xy).all() or not np.isfinite(yaw).all() or not np.isfinite(pose).all()
            or not math.isfinite(requested_mps) or requested_mps<0 or not math.isfinite(sensor_age) or sensor_age<0
            or measured_curvature is not None and not math.isfinite(measured_curvature)):
        raise ValueError('Invalid guard speed preview input')
    delta=np.diff(xy,axis=0);lengths=np.linalg.norm(delta,axis=1)
    if np.any(lengths<=1e-6):raise ValueError('Disconnected guard speed preview path')
    if len(objects)>200:raise ValueError('Guard speed preview obstacle overload')
    objects=prepare_static_obstacles(objects)
    physical_limit=envelope.route_curvature_limit
    if not math.isfinite(envelope.front) or envelope.front<0:raise ValueError('Invalid preview front distance')
    arc=np.r_[0.,np.cumsum(lengths)]
    # Segment projection avoids treating a point behind the car as extra time
    # available to decelerate.
    fractions=np.clip(np.sum((pose[:2]-xy[:-1])*delta,axis=1)/(lengths*lengths),0.,1.)
    projections=xy[:-1]+fractions[:,None]*delta
    nearest=int(np.argmin(np.linalg.norm(projections-pose[:2],axis=1)))
    progress=float(arc[nearest]+fractions[nearest]*lengths[nearest])
    curvature=np.gradient(yaw,arc)
    nominal_current=float(np.clip(np.interp(progress,arc,curvature),-physical_limit,physical_limit))
    tracking_heading=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    tracking_curvature=np.abs(np.gradient(tracking_heading,arc))
    def controller_k(at,position,heading,velocity):
        geometry=pursuit_geometry(xy,arc,tracking_curvature,at,[*position,heading,velocity],pursuit_settings,
            **({"current_curvature":float(np.clip(commanded_curvature,-physical_limit,physical_limit)) if commanded_curvature is not None else nominal_current} if pursuit_settings.control_prediction_s else {}))
        if not geometry.trackable:
            if arc[-1]-at<.65 and np.linalg.norm(xy[-1]-position)<.8:return 0.
            raise ValueError('Guard preview controller target behind vehicle')
        return float(np.clip(math.tan(geometry.desired_steer*pursuit_settings.max_steer_rad)/pursuit_settings.wheelbase,-physical_limit,physical_limit))
    if pursuit_settings is not None:nominal_current=controller_k(progress,pose[:2],pose[2],pose[3])
    acceleration=2. if pursuit_settings is None else pursuit_settings.acceleration_mps2
    if not math.isfinite(acceleration) or acceleration<=0:raise ValueError('Invalid controller acceleration')
    if commanded_curvature is not None and not math.isfinite(commanded_curvature):raise ValueError('Invalid commanded curvature')
    held=None if commanded_curvature is None else float(np.clip(commanded_curvature,-physical_limit,physical_limit))
    observed=None if measured_curvature is None else float(np.clip(measured_curvature,-physical_limit,physical_limit))
    bias=0. if observed is None else observed-(held if pursuit_settings is not None and held is not None else nominal_current)
    speed=max(0.,float(pose[3]));limit=max(speed,float(requested_mps))
    stopping=limit*(settings.reaction_s+sensor_age)+limit*limit/(2*settings.planning_deceleration)+settings.clearance_m
    horizon=min(float(arc[-1]-progress),stopping+envelope.front)
    delay_reserve=max(envelope.front,limit*(settings.reaction_s+sensor_age))
    report=dict(speed_limit_mps=float(requested_mps),reason='GUARD_PREVIEW_CLEAR',samples=[],
                horizon_m=horizon,deceleration_delay_reserve_m=delay_reserve,approximate_sampling=True,live_guardian_required=True,
                measured_curvature=observed,nominal_curvature_at_vehicle=nominal_current,curvature_bias=bias,evaluated_arcs=0,
                curvature_model='SHARED_PURE_PURSUIT' if pursuit_settings is not None else 'GEOMETRIC_PATH',
                commanded_curvature=held,base_sample_budget=settings.max_samples,
                near_sample_budget=len(settings.near_samples_m),
                configured_near_sample_stations_m=[float(s) for s in settings.near_samples_m],
                planning_deceleration_mps2=float(settings.planning_deceleration),
                base_sample_stations_m=[],added_near_sample_stations_m=[],
                controller_rollout_enabled=settings.controller_rollout,controller_rollout_samples=[],controller_rollout_skipped=[])
    if not objects or requested_mps==0:
        report['processing_ms']=(time.perf_counter()-started)*1000.;return report
    eligible=np.flatnonzero((arc>=progress)&(arc<=progress+horizon))
    # Include each turn direction's curvature peak in addition to distance
    # samples: a narrow bend must not disappear between uniform stations.
    extrema=[]
    if len(eligible):
        for index in (eligible[int(np.argmin(curvature[eligible]))],eligible[int(np.argmax(curvature[eligible]))]):
            if abs(curvature[index])>1e-4 and float(arc[index]-progress) not in extrema:extrema.append(float(arc[index]-progress))
    uniform=np.linspace(0.,horizon,settings.max_samples-len(extrema))
    base_stations=sorted(set(float(s) for s in uniform)|set(extrema))
    # Supplement the original coverage; never exchange a distant original
    # station for a closer one. Filtering/dedup keeps the extra budget <=2.
    stations=sorted(set(base_stations)|{float(s) for s in settings.near_samples_m if s<=horizon})
    if pursuit_settings is not None:
        # The follower stops/finishes at its endpoint; no sustained steering
        # arc is commanded from that future pose. Actual endpoint occupancy
        # remains covered by the full-path check and independent live guard.
        done=arc[-1]-progress<.65 and np.linalg.norm(xy[-1]-pose[:2])<.8
        stations=[station for station in stations if arc[-1]-(progress+station)>=.65 or station==0. and not done]
    report['base_sample_stations_m']=[s for s in base_stations if s in stations]
    report['added_near_sample_stations_m']=[s for s in stations if s not in base_stations]
    eta=arrival_times(np.array(stations),speed,max(speed,float(requested_mps),.3),acceleration=acceleration)
    cap=float(requested_mps)
    for station,seconds in zip(stations,eta):
        at=progress+station;k=float(np.clip(np.interp(at,arc,curvature),-physical_limit,physical_limit))
        adjusted=float(np.clip(k+bias,-physical_limit,physical_limit))
        position=np.array([np.interp(at,arc,xy[:,j]) for j in (0,1)])
        heading=float(np.interp(at,arc,yaw))
        if station==0:position=pose[:2];heading=float(pose[2])
        predicted=_forecast(objects,float(seconds))
        if pursuit_settings is not None:
            # Use the tracker's configured speed ramp. Check both its
            # current-speed lookahead and prospective accelerated lookahead.
            prospective=min(max(speed,float(requested_mps)),math.sqrt(speed*speed+2.*acceleration*station))
            k=controller_k(at,position,heading,speed)
            variants=[k,controller_k(at,position,heading,prospective)]
            if held is not None:
                initial=math.atan(held*pursuit_settings.wheelbase)/pursuit_settings.max_steer_rad
                for value in list(variants):
                    desired=math.atan(value*pursuit_settings.wheelbase)/pursuit_settings.max_steer_rad
                    rate=pursuit_settings.steering_rate_per_second
                    limited=float(np.clip(desired,initial-rate*seconds,initial+rate*seconds))
                    variants.append(value if limited==desired else math.tan(limited*pursuit_settings.max_steer_rad)/pursuit_settings.wheelbase)
            variants=list(dict.fromkeys(float(np.clip(value,-physical_limit,physical_limit)) for value in variants))
            nominal_guard=braking_envelope([*position,heading,speed],predicted,envelope,float(requested_mps),k,sensor_age,
                settings.reaction_s,settings.deceleration_mps2,settings.clearance_m)
            report['evaluated_arcs']+=1;guard=nominal_guard;biased_guard=None
            cases=[dict(curvature=k,limit_mps=nominal_guard['safe_speed_limit_mps'])]
            candidates=variants[1:]+([float(np.clip(value+bias,-physical_limit,physical_limit)) for value in variants] if abs(bias)>1e-9 else [])
            for value in dict.fromkeys(candidates):
                if value==k:continue
                alternative=braking_envelope([*position,heading,speed],predicted,envelope,float(requested_mps),value,sensor_age,
                    settings.reaction_s,settings.deceleration_mps2,settings.clearance_m)
                report['evaluated_arcs']+=1;cases.append(dict(curvature=value,limit_mps=alternative['safe_speed_limit_mps']))
                if value==float(np.clip(k+bias,-physical_limit,physical_limit)):biased_guard=alternative
                if alternative['safe_speed_limit_mps']<guard['safe_speed_limit_mps']:guard=alternative
            adjusted=float(np.clip(k+bias,-physical_limit,physical_limit))
        else:
            cases=None
            guard=braking_envelope([*position,heading,speed],predicted,envelope,float(requested_mps),k,sensor_age,
                settings.reaction_s,settings.deceleration_mps2,settings.clearance_m)
            report['evaluated_arcs']+=1;nominal_guard=guard;biased_guard=None
        if pursuit_settings is None and abs(adjusted-k)>1e-9:
            biased_guard=braking_envelope([*position,heading,speed],predicted,envelope,float(requested_mps),adjusted,sensor_age,
                settings.reaction_s,settings.deceleration_mps2,settings.clearance_m)
            report['evaluated_arcs']+=1
            if biased_guard['safe_speed_limit_mps']<guard['safe_speed_limit_mps']:guard=biased_guard
        future_limit=float(guard['safe_speed_limit_mps'])
        # Allow a command/reaction delay before deceleration starts, as well as
        # starting before the front enters the bend. These are two lower bounds
        # on the same reserve (max, not their sum). The future guardian limit's
        # own reaction budget remains intact for a future obstacle encounter.
        available=max(0.,station-delay_reserve)
        entry=math.sqrt(future_limit*future_limit+2*settings.planning_deceleration*available) if math.isfinite(future_limit) else float(requested_mps)
        cap=min(cap,entry)
        report['samples'].append(dict(station_m=station,arrival_s=float(seconds),curvature=k,
            controller_cases=[dict(curvature=item['curvature'],limit_mps=item['limit_mps'] if math.isfinite(item['limit_mps']) else None) for item in cases] if cases is not None else None,
            bias_adjusted_curvature=adjusted,
            nominal_guard_limit_mps=float(nominal_guard['safe_speed_limit_mps']) if math.isfinite(nominal_guard['safe_speed_limit_mps']) else None,
            biased_guard_limit_mps=float(biased_guard['safe_speed_limit_mps']) if biased_guard is not None and math.isfinite(biased_guard['safe_speed_limit_mps']) else None,
            guard_limit_mps=future_limit if math.isfinite(future_limit) else None,
            entry_limit_mps=entry,clearance_m=guard['clearance_m'],guard_emergency=bool(guard['emergency'])))
    if settings.controller_rollout:
        near=(sorted({float(s) for s in stations if float(s)>0.}) if settings.controller_rollout_full_horizon
            else sorted({float(s) for s in settings.near_samples_m if float(s)>0. and float(s) in stations}))
        rolled,skipped=_controller_rollouts(xy,arc,tracking_curvature,progress,pose,near,pursuit_settings,held,bias,
            max_steps=1024 if settings.controller_rollout_full_horizon else 256)
        report['controller_rollout_skipped']=skipped
        for sample in rolled:
            predicted=_forecast(objects,sample['arrival_s'])
            guard=braking_envelope(sample['pose'],predicted,envelope,float(requested_mps),sample['curvature'],sensor_age,
                settings.reaction_s,settings.deceleration_mps2,settings.clearance_m)
            report['evaluated_arcs']+=1
            future=float(guard['safe_speed_limit_mps']);available=max(0.,sample['station_m']-delay_reserve)
            entry=math.sqrt(future*future+2.*settings.planning_deceleration*available) if math.isfinite(future) else float(requested_mps)
            cap=min(cap,entry)
            report['controller_rollout_samples'].append(dict(
                **{key:value for key,value in sample.items() if key!='pose'},pose=sample['pose'].tolist(),
                guard_limit_mps=future if math.isfinite(future) else None,entry_limit_mps=entry,
                clearance_m=guard['clearance_m'],guard_emergency=bool(guard['emergency'])))
    report.update(speed_limit_mps=cap,reason='GUARD_PREVIEW_LIMIT' if cap+1e-9<requested_mps else 'GUARD_PREVIEW_CLEAR',
                  processing_ms=(time.perf_counter()-started)*1000.)
    return report
