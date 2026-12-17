"""Map-frame CV Kalman tracking and persistent geometric shape estimation.

Heading is an undirected body axis. These tracks do not assign semantic classes.
"""
import math
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment
from .heading_confidence import HeadingConfidence
from .target_motion import transition,turn_rate,update_turn,prediction_scale,display_age_limit,suppress_duplicate_ghosts,update_motion_evidence


def axis_difference(a,b):
    return (a-b+math.pi/2)%math.pi-math.pi/2


def projected_size(item,yaw):
    support=item.get('support_points')
    if support is None or len(support)<2:return item['size'].copy()
    c,s=math.cos(yaw),math.sin(yaw)
    xy=support[:,:2]@np.array([[c,-s],[s,c]])
    return np.r_[np.ptp(xy,axis=0),np.ptp(support[:,2])]


def predict(track,stamp):
    dt=max(0.,stamp-track['filter_time'])
    if not dt:return
    f=transition(dt,turn_rate(track))
    g=np.array([[dt*dt/2,0],[0,dt*dt/2],[dt,0],[0,dt]])
    track['kf']=f@track['kf']
    track['cov']=f@track['cov']@f.T+g@g.T*2.**2
    track['filter_time']=stamp
    track['center'][:2]=track['kf'][:2]
    track['velocity'][:2]=track['kf'][2:]


def anchored_center(track,item):
    """A visible face constrains a full box center; it is not the full center."""
    support=item.get('support_points')
    center=item['center'].copy()
    if support is None or len(support)<2 or track['hits']<5:return center
    c,s=math.cos(track['yaw']),math.sin(track['yaw']);axes=np.array([[c,-s],[s,c]])
    xy=support[:,:2]@axes;lo,hi=xy.min(axis=0),xy.max(axis=0)
    predicted=track['kf'][:2]@axes
    extents=hi-lo
    for i in range(2):
        # Only anchor an incomplete face. Complete observations still correct
        # the filter normally, allowing acceleration and turns to be measured.
        if extents[i]<track['size'][i]*.65:
            lower=hi[i]-track['size'][i]/2;upper=lo[i]+track['size'][i]/2
            if lower<=upper:predicted[i]=np.clip(predicted[i],lower,upper)
        else:predicted[i]=(lo[i]+hi[i])/2
    center[:2]=predicted@axes.T
    return center


def update_display_kind(track,stamp):
    """Debounce render-only category without changing geometric motion flags."""
    desired='structure' if track.get('structure') else ('pillar' if track.get('pillar') else 'box')
    if 'display_kind' not in track:
        track['display_kind']=desired;track['display_switched_at']=stamp
    if desired==track['display_kind']:
        track['display_candidate']=None;track['display_candidate_count']=0;return
    if track.get('display_candidate')!=desired:
        track['display_candidate']=desired;track['display_candidate_since']=stamp;track['display_candidate_count']=1
    else:track['display_candidate_count']+=1
    if (track['display_candidate_count']>=6 and stamp-track['display_candidate_since']>=.7
            and stamp-track.get('display_switched_at',stamp)>=2.):
        track['display_kind']=desired;track['display_switched_at']=stamp
        track['display_candidate']=None;track['display_candidate_count']=0


class ObstacleTracker:
    def __init__(self,min_hits=2,max_age=.25,gate=1.8):
        self.min_hits=min_hits;self.max_age=max_age;self.gate=gate
        self.tracks={};self.next_id=1;self.last_stamp=None
        self.created=0;self.expired=0;self.matched=0

    def reset(self):
        self.tracks={};self.last_stamp=None

    def shape_update(self,track,new,stamp,dt,center):
        track['history'].append((stamp,new.copy()))
        while track['history'] and stamp-track['history'][0][0]>.8:track['history'].popleft()
        headings=[axis_difference(item['yaw'],track['yaw']) for _,item in track['history']
                  if item['size'][0]>max(.1,item['size'][1])*1.2
                  and abs(axis_difference(item['yaw'],track['yaw']))<=math.radians(30)]
        shape_delta=float(np.median(headings)) if headings else 0.
        speed=np.linalg.norm(track['kf'][2:])
        track['trajectory'].append((stamp,track['kf'][:2].copy()))
        while track['trajectory'] and stamp-track['trajectory'][0][0]>1.2:track['trajectory'].popleft()
        old_t,old_p=track['trajectory'][0]
        displacement=track['kf'][:2]-old_p
        # Motion axis is used only after a persistent, measurable trajectory.
        # Modulo-pi treats reverse travel as the same body axis. Low speed and
        # inconsistent transverse motion cannot rotate an established box.
        motion_reliable=(stamp-old_t>=.6 and np.linalg.norm(displacement)>.8 and speed>.8
                         and np.max(np.diag(track['cov'])[2:])<2.)
        # Recover a bad initial face axis only from sustained consensus,
        # never from a single 90-degree observation.
        recent=[item for _,item in list(track['history'])[-5:]]
        recover_axis=False
        if len(recent)==5:
            angles=np.array([item['yaw'] for item in recent])
            consensus=.5*math.atan2(np.sin(2*angles).mean(),np.cos(2*angles).mean())
            spread=max(abs(axis_difference(a,consensus)) for a in angles)
            if spread<math.radians(6) and all(item['size'][0]>2.5 and item['size'][1]>.6 and item['size'][0]>item['size'][1]*1.5 for item in recent):
                recover_axis=abs(axis_difference(consensus,track['yaw']))>math.radians(30)
                if recover_axis:shape_delta=axis_difference(consensus,track['yaw'])
        delta=.2*shape_delta
        track['heading_source']='shape' if headings else 'held'
        if motion_reliable and not track.get('structure') and not track.get('pillar'):
            course=math.atan2(displacement[1],displacement[0])
            motion_delta=axis_difference(course,track['yaw'])
            if abs(motion_delta)<math.radians(35):
                delta=.15*shape_delta+.35*motion_delta
                track['heading_source']='shape+trajectory'
        delta=float(np.clip(delta,-math.radians(35)*dt,math.radians(35)*dt))
        previous_yaw=track['yaw']
        track['yaw']+=delta
        course=math.atan2(displacement[1],displacement[0]) if motion_reliable else None
        policy=track['heading_policy']
        track['yaw']=policy.update(new,stamp,speed,float(np.max(np.diag(track['cov'])[2:])),track['yaw'],course)
        if (not policy.stopped and course is not None and policy.trusted is not None
                and abs(axis_difference(policy.trusted,course))<math.radians(15)
                and abs(axis_difference(policy.trusted,previous_yaw))>math.radians(35)):
            # Verified historical body evidence + persistent motion can recover
            # an axis that the old continuity gate would reject forever.
            correction=np.clip(axis_difference(policy.trusted,previous_yaw),-math.radians(35)*dt,math.radians(35)*dt)
            track['yaw']=previous_yaw+float(correction)
            track['heading_source']='verified_trajectory_recovery'
        track['heading_confidence']=policy.confidence
        track['motion_state']='stopped' if policy.stopped else 'moving_or_pending'
        track['heading_mode']=policy.mode
        vehicle_shape=(track['size'][0]>2.5 and track['size'][1]>.6 and track['size'][2]>.5
                       and not new.get('structure') and not track.get('pillar'))
        track['heading_uncertain']=bool(vehicle_shape and policy.trusted is None)
        if policy.stopped:track['heading_source']=policy.mode
        estimates=[projected_size(item,track['yaw']) for _,item in track['history']]
        target=np.median(estimates,axis=0)
        angle_ok=abs(axis_difference(new['yaw'],track['yaw']))<math.radians(25)
        ratio=projected_size(new,track['yaw'])/np.maximum(track['size'],.15)
        shape_ok=angle_ok and np.all((ratio>.65)&(ratio<1.4))
        # Once initialized, partial views do not shrink the object, and merged
        # detections do not inflate it. Persistent complete views can adapt it.
        if track['hits']<5:
            track['size']+=.25*(target-track['size'])
        elif len(recent)==5 and not track.get('structure') and not recover_axis:
            # A partial initial detection must not permanently lock a tiny box.
            # Require five mutually consistent, aligned, compact observations.
            sizes=np.array([projected_size(item,track['yaw']) for item in recent])
            candidate=np.median(sizes,axis=0)
            consistent=np.all(np.ptp(sizes,axis=0)<np.maximum(.15,candidate*.15))
            aligned=all(abs(axis_difference(item['yaw'],track['yaw']))<math.radians(15) for item in recent)
            bounded=candidate[0]<7. and candidate[1]<3.5 and candidate[2]<3.5
            growing=np.any(candidate>track['size']*1.4)
            if consistent and aligned and bounded and growing:
                track['size']+=.3*(candidate-track['size'])
                track['good_shapes'].clear();track['local_support'].clear()
        if track['hits']>=5 and shape_ok:
            track['good_shapes'].append(target)
            if len(track['good_shapes'])>=3:
                estimate=np.median(track['good_shapes'],axis=0)
                track['size']+=.06*(estimate-track['size'])
        track['shape_update_accepted']=bool(shape_ok)
        # Keep a small object-local support history. Align each observation by
        # the tracked translation and body axis; never union moving world clouds.
        support=new.get('support_points')
        if support is not None and len(support)>=2 and shape_ok:
            c,s=math.cos(track['yaw']),math.sin(track['yaw']);axes=np.array([[c,-s],[s,c]])
            local=support-center
            local[:,:2]=local[:,:2]@axes
            track['local_support'].append((stamp,local))
        while track['local_support'] and stamp-track['local_support'][0][0]>.8:track['local_support'].popleft()
        if shape_ok and len(track['local_support'])>=3:
            fused=np.vstack([points for _,points in track['local_support']])
            fused_size=np.quantile(fused,.98,axis=0)-np.quantile(fused,.02,axis=0)
            relative=fused_size/np.maximum(track['size'],.15)
            if np.all((relative>.75)&(relative<1.3)):
                track['size']+=.03*(fused_size-track['size'])
        votes=[max(item['size'][:2])<.9 and item['size'][2]>.8 for _,item in track['history']]
        track['pillar']=sum(votes)>len(votes)/2
        track['structure']=sum(bool(item.get('structure')) for _,item in track['history'])>len(track['history'])/2
        update_display_kind(track,stamp)

    def update(self,detections,stamp):
        if self.last_stamp==stamp:return self.visible(stamp)
        if self.last_stamp is not None and stamp<self.last_stamp:self.reset()
        self.last_stamp=stamp
        before=len(self.tracks)
        self.tracks={k:t for k,t in self.tracks.items() if stamp-t['last_seen']<=self.max_age}
        self.expired+=before-len(self.tracks)
        for track in self.tracks.values():predict(track,stamp)
        ids=list(self.tracks);matched=set()
        if ids and detections:
            cost=np.full((len(ids),len(detections)),1e6)
            for i,key in enumerate(ids):
                track=self.tracks[key]
                uncertainty=track['cov'][:2,:2]+np.eye(2)*.3**2
                precision=np.linalg.solve(uncertainty,np.eye(2))
                b=np.sort(track['size'][:2])+.3
                for j,new in enumerate(detections):
                    if bool(new.get('surface_only'))!=bool(track.get('surface_only')):continue
                    center=anchored_center(track,new);innovation=center[:2]-track['kf'][:2]
                    distance=np.linalg.norm(innovation)
                    if distance>=self.gate:continue
                    # Shape/innovation tests only matter for spatially possible
                    # matches. The covariance precision is shared per track.
                    a=np.sort(new['size'][:2])+.3
                    ratio=max(np.max(a/b),np.max(b/a))
                    if ratio>=8.:continue
                    if ratio>=4.:
                        partial=(new.get('support_points') is not None and track['hits']>=5
                                 and np.any(projected_size(new,track['yaw'])[:2]<track['size'][:2]*.65))
                        if not partial:continue
                    mahal=float(innovation@precision@innovation)
                    if mahal<16.:
                        cost[i,j]=distance+.08*mahal+.15*math.log(ratio)
            rows,cols=linear_sum_assignment(cost)
            for i,j in zip(rows,cols):
                if cost[i,j]>=1e5:continue
                track=self.tracks[ids[i]];new=detections[j]
                dt=max(.01,min(.6,stamp-track['last_seen']))
                center=anchored_center(track,new)
                innovation=center[:2]-track['kf'][:2]
                partial=np.any(projected_size(new,track['yaw'])[:2]<track['size'][:2]*.65)
                r=np.eye(2)*(.45 if partial else .22)**2
                h=np.eye(2,4);s=h@track['cov']@h.T+r
                k=np.linalg.solve(s,(track['cov']@h.T).T).T
                track['kf']+=k@innovation
                # Joseph covariance update preserves positive semidefiniteness.
                a=np.eye(4)-k@h
                track['cov']=a@track['cov']@a.T+k@r@k.T
                track['center'][:2]=track['kf'][:2]
                track['center'][2]+=.25*(center[2]-track['center'][2])
                track['velocity'][:2]=track['kf'][2:]
                track['prediction_error']=.75*track.get('prediction_error',0.)+.25*float(np.linalg.norm(innovation))
                update_motion_evidence(track,new,dt,stamp)
                update_turn(track,new,dt)
                self.shape_update(track,new,stamp,dt,center)
                track['last_observed_kf']=track['kf'].copy()
                track.update(shadow_suppressed=False,measurement=new['center'].copy(),last_seen=stamp,hits=track['hits']+1,
                             source_id=int(new.get('source_id',new.get('id',0))),ground_only=bool(new.get('ground_only')),
                             display_suppressed=bool(new.get('display_suppressed')),
                             support_points=new.get('support_points'),observed_box=new.get('observed_box'),
                             wall_segments=new.get('wall_segments'),surface_only=bool(new.get('surface_only')),partial_observation=bool(new.get('partial_observation')))
                self.matched+=1;matched.add(j)
        for index,new in enumerate(detections):
            if index in matched:continue
            center=new['center'].copy()
            track={**new,'center':center,'size':new['size'].copy(),
                   'measurement':center.copy(),'velocity':np.zeros(3),
                   'kf':np.r_[center[:2],0.,0.],'last_observed_kf':np.r_[center[:2],0.,0.],
                   'turn_rate':0.,'turn_confidence':0.,'turn_hint':False,'prediction_error':0.,
                   'motion_verified':False,'cov':np.diag([.25,.25,9.,9.]),'filter_time':stamp,
                   'last_seen':stamp,'hits':1,'id':self.next_id,
                   'history':deque([(stamp,new.copy())],maxlen=9),
                   'trajectory':deque([(stamp,center[:2].copy())],maxlen=16),
                   'good_shapes':deque(maxlen=7),'local_support':deque(maxlen=7),'render_cache':{},
                   'heading_source':'held','shape_update_accepted':False,
                   'heading_policy':HeadingConfidence(),'heading_confidence':0.,
                   'motion_state':'moving_or_pending','heading_mode':'uncertain',
                   'heading_uncertain':bool(new['size'][0]>2.5 and new['size'][1]>.6 and new['size'][2]>.5 and not new.get('structure')),
                   'pillar':max(new['size'][:2])<.9 and new['size'][2]>.8}
            update_display_kind(track,stamp)
            self.tracks[self.next_id]=track;self.next_id+=1;self.created+=1
        return self.visible(stamp)

    def display_item(self,track,stamp):
        age=max(0.,stamp-track['last_seen'])
        item=dict(track,coasting=age>.05,observation_age=age)
        item['center']=track['center'].copy();item['velocity']=track['velocity'].copy()
        item['coast_yaw_delta']=0.
        if item['coasting'] and not track.get('structure'):
            dt=min(age,.25*prediction_scale(track))
            initial=track.get('last_observed_kf',track['kf'])
            state=transition(dt,turn_rate(track))@initial
            item['center'][:2]=state[:2];item['velocity'][:2]=state[2:]
            item['coast_yaw_delta']=turn_rate(track)*dt
            item['yaw']=track['yaw']+item['coast_yaw_delta']
        return item

    def preview(self,stamp,max_age=.8):
        # Read-only; preserve measurement time for late valid scans.
        items=[self.display_item(t,stamp) for t in self.tracks.values()
               if t['hits']>=self.min_hits and 0<=stamp-t['last_seen']<=display_age_limit(t,min(max_age,self.max_age))]
        return suppress_duplicate_ghosts(items)

    def visible(self,stamp):
        items=[self.display_item(t,stamp) for t in self.tracks.values()
               if t['hits']>=self.min_hits and stamp-t['last_seen']<=display_age_limit(t,self.max_age)]
        shown=suppress_duplicate_ghosts(items)
        for item in items:
            if item.get('shadow_suppressed'):self.tracks[item['id']]['shadow_suppressed']=True
        return shown
