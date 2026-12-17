"""Distance-based speed envelope; km/h externally, metres internally."""
import math
import numpy as np

class SpeedProfile:
    def __init__(self, xy, cruise=50., corner=20., deceleration=2.):
        self.arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        # Estimate curvature over a 6m neighbourhood to suppress point jitter.
        before=np.maximum(0.,self.arc-3.);after=np.minimum(self.arc[-1],self.arc+3.)
        p0=np.column_stack([np.interp(before,self.arc,xy[:,j]) for j in (0,1)])
        p1=np.column_stack([np.interp(after,self.arc,xy[:,j]) for j in (0,1)])
        heading=np.unwrap(np.arctan2((p1-p0)[:,1],(p1-p0)[:,0]))
        curvature=np.abs(np.gradient(heading,self.arc))
        self.corners=curvature>=.015  # radius roughly <=67m
        # Keep corner cap for 3m either side of detected curvature.
        detected=self.arc[self.corners]
        if len(detected):
            idx=np.searchsorted(detected,self.arc)
            distance=np.minimum(abs(self.arc-detected[np.clip(idx,0,len(detected)-1)]),
                                abs(self.arc-detected[np.clip(idx-1,0,len(detected)-1)]))
            self.corners=distance<=3.
        speed=np.where(self.corners,min(corner,cruise),cruise)/3.6
        speed[-1]=0.
        for i in range(len(speed)-2,-1,-1):
            speed[i]=min(speed[i],np.sqrt(speed[i+1]**2+2*deceleration*(self.arc[i+1]-self.arc[i])))
        self.speed_kmh=speed*3.6
    def at(self,progress):
        return float(np.interp(progress,self.arc,self.speed_kmh))


def local_speed_limit(xy, cruise, terminal=False, deceleration=2., lateral_acceleration=1.5,front_buffer=0.):
    """Entry km/h limit for upcoming curvature and a real route destination."""
    xy=np.asarray(xy,float)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    if len(xy)<3 or not np.isfinite(xy).all() or np.any(np.diff(arc)<=1e-6):
        raise ValueError('Invalid speed-profile geometry')
    before=np.maximum(0.,arc-1.5);after=np.minimum(arc[-1],arc+1.5)
    delta=np.column_stack([np.interp(after,arc,xy[:,j])-np.interp(before,arc,xy[:,j]) for j in (0,1)])
    heading=np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
    curvature=np.abs(np.gradient(heading,arc))
    limits=np.minimum(cruise/3.6,np.sqrt(lateral_acceleration/np.maximum(curvature,1e-6)))
    if not np.isfinite(front_buffer) or front_buffer<0:raise ValueError('Invalid speed preview buffer')
    entry=float(np.min(np.sqrt(limits**2+2*deceleration*np.maximum(0.,arc-front_buffer))))
    # The front-buffer anticipates bends, not the destination. Moving a goal
    # stop backwards by the bumper distance would strand the car before arrival.
    if terminal:entry=min(entry,float(np.sqrt(2*deceleration*arc[-1])))
    return float(min(cruise,entry*3.6))


def route_speed_limit(xy,cruise,terminal=False,deceleration=2.,lateral_acceleration=1.5,
                      front_buffer=0.,fixed_cruise_speed=False):
    """Desired entry km/h, optionally omitting comfort curvature slowdown.

    Fixed cruise retains the real destination's braking envelope. Geometry,
    occupancy/guardian limits and finite-prefix braking remain separate checks.
    """
    if not fixed_cruise_speed:
        return local_speed_limit(xy,cruise,terminal,deceleration,lateral_acceleration,front_buffer)
    xy=np.asarray(xy,float)
    if xy.ndim!=2 or xy.shape[1]!=2 or len(xy)<3 or not np.isfinite(xy).all():
        raise ValueError('Invalid speed-profile geometry')
    lengths=np.linalg.norm(np.diff(xy,axis=0),axis=1)
    if np.any(lengths<=1e-6):raise ValueError('Invalid speed-profile geometry')
    if not math.isfinite(cruise) or cruise<0 or not math.isfinite(deceleration) or deceleration<=0:
        raise ValueError('Invalid route speed policy')
    if not np.isfinite(front_buffer) or front_buffer<0:raise ValueError('Invalid speed preview buffer')
    entry=cruise/3.6
    if terminal:entry=min(entry,math.sqrt(2*deceleration*float(np.cumsum(lengths)[-1])))
    return float(min(cruise,entry*3.6))


def finite_prefix_speed_limit(xy,pose,limit,front,reaction=.85,deceleration=2.):
    """Entry m/s cap before an actual known nonterminal prefix runs out.

    Preserve the existing front and measured-speed reaction reserve. A real
    terminal destination uses route_speed_limit's unshifted stop instead.
    """
    xy=np.asarray(xy,float);pose=np.asarray(pose,float)
    v=np.diff(xy,axis=0);length=np.linalg.norm(v,axis=1)
    t=np.clip(np.sum((pose[:2]-xy[:-1])*v,axis=1)/(length*length),0.,1.)
    i=int(np.argmin(np.linalg.norm(xy[:-1]+t[:,None]*v-pose[:2],axis=1)))
    remaining=float((1.-t[i])*length[i]+length[i+1:].sum())
    reserve=front+max(0.,pose[3])*reaction
    return min(limit,math.sqrt(2*deceleration*max(0.,remaining-reserve)))


def terminal_speed_limit(xy,pose,limit,deceleration=1.,response_s=.5):
    """Stop at the actual goal with response time, without moving its anchor."""
    if not all(math.isfinite(v) and v>0 for v in (deceleration,response_s)):
        raise ValueError('Invalid terminal response policy')
    xy=np.asarray(xy,float);pose=np.asarray(pose,float)
    d=np.diff(xy,axis=0);length=np.linalg.norm(d,axis=1)
    if len(length)<2 or not np.isfinite(xy).all() or np.any(length<=1e-6):raise ValueError('Invalid terminal geometry')
    f=np.clip(np.sum((pose[:2]-xy[:-1])*d,axis=1)/length**2,0.,1.)
    i=int(np.argmin(np.linalg.norm(xy[:-1]+f[:,None]*d-pose[:2],axis=1)))
    remaining=float((1-f[i])*length[i]+length[i+1:].sum())
    delay=deceleration*response_s
    return min(limit,max(0.,math.sqrt(delay*delay+2*deceleration*remaining)-delay))
