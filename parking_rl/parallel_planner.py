"""Training-only bounded hybrid search; final trajectories require Gym replay.

Search uses a static map and kinematic arcs. It is never embedded in a PPO
checkpoint and its geometric feasibility is not a learned-policy success.
"""
import heapq
import math
import time
import numpy as np
from .geometry import rotation,rectangle,wrap,contained


class ParallelPlanner:
    def __init__(self,env,margin=.025,paint_mode='hard',curvature_scale=1.,forbidden_areas=None):
        if paint_mode not in ('hard','penalize'):raise ValueError('Unknown paint planning mode')
        if not math.isfinite(curvature_scale) or not 0<curvature_scale<=1:raise ValueError('Invalid planning curvature scale')
        self.c=env.c;self.goal=env.goal.copy();self.turn=rotation(self.goal[2]);self.margin=margin
        self.curvature_limit=math.tan(self.c['max_steer'])/self.c['wheelbase']*curvature_scale
        self.paint_mode=paint_mode;self.paint_union=None
        self.forbidden=None
        if forbidden_areas:
            import shapely
            self.forbidden_shapely=shapely
            self.forbidden=shapely.union_all([shapely.Polygon(p) for p in forbidden_areas])
        if paint_mode=='penalize':
            import shapely
            self.shapely=shapely;self.paint_union=shapely.union_all(shapely.polygons(env.paint.polygons))
        obstacles=[*env.obstacles,*(env.paint.polygons if paint_mode=='hard' else [])]
        polygons=[(p-self.goal[:2])@self.turn for p in obstacles]
        self.drivable=env.drivable
        if self.drivable is None:polygons=[p for p in polygons if np.all(p.max(0)>[-12.,-5.]) and np.all(p.min(0)<[16.,10.])]
        self.polys=np.asarray(polygons,float).reshape(-1,4,2);self.low=self.polys.min(1);self.high=self.polys.max(1)
        edges=self.polys[:,1:3]-self.polys[:,:2];self.axes=edges/np.linalg.norm(edges,axis=2,keepdims=True)
        x0,x1,y0,y1=env.sim['bounds']
        self.world_bounds=[x0,x1,y0,y1]
        boundary=(np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])-self.goal[:2])@self.turn
        self.bounds=[*boundary.min(0),*boundary.max(0)]
        self.bay=dict(polygon=((np.array(env.bay['polygon'])-self.goal[:2])@self.turn).tolist())
        self.goal_margin=env.sim['containment_margin']+env.bay.get('boundary_line_width',0.)/2

    def bodies(self,poses):
        a=np.asarray(poses);theta=a[:,2];co=np.cos(theta);si=np.sin(theta)
        local=np.array([[self.c['front'],self.c['width']/2],[-self.c['rear'],self.c['width']/2],
                        [-self.c['rear'],-self.c['width']/2],[self.c['front'],-self.c['width']/2]])
        turn=np.stack([np.stack([co,-si],1),np.stack([si,co],1)],1)
        return np.einsum('kj,nij->nki',local,turn)+a[:,None,:2]

    def valid(self,poses):
        poses=np.asarray(poses);body=self.bodies(poses);lo=body.min(1);hi=body.max(1)
        world=body@self.turn.T+self.goal[:2];world_lo=world.min(1);world_hi=world.max(1)
        x0,x1,y0,y1=self.world_bounds
        valid=(world_lo[:,0]>=x0)&(world_hi[:,0]<=x1)&(world_lo[:,1]>=y0)&(world_hi[:,1]<=y1)
        near=np.all((hi[:,None,:]+self.margin>=self.low)&(lo[:,None,:]-self.margin<=self.high),axis=2)
        n,m=np.nonzero(near)
        if len(n):
            co=np.cos(poses[n,2]);si=np.sin(poses[n,2]);body_axes=np.stack([np.stack([co,si],1),np.stack([-si,co],1)],1)
            axes=np.concatenate([body_axes,self.axes[m]],1)
            left=np.einsum('nkj,nij->nik',body[n],axes);right=np.einsum('nkj,nij->nik',self.polys[m],axes)
            separate=(left.max(2)+self.margin<right.min(2))|(right.max(2)+self.margin<left.min(2))
            valid[np.unique(n[~separate.any(1)])]=False
        indices=np.flatnonzero(valid)
        if self.drivable is not None and len(indices):valid[indices]&=self.drivable.covers_many(world[indices],self.margin)
        indices=np.flatnonzero(valid)
        if self.forbidden is not None and len(indices):
            s=self.forbidden_shapely
            bodies=s.buffer(s.polygons(world[indices]),self.margin)
            valid[indices]&=~s.intersects(self.forbidden,bodies)
        return valid

    @staticmethod
    def advance(pose,distance,curvature):
        x,y,theta=pose;angle=theta+distance*curvature
        if abs(curvature)<1e-9:return np.array([x+distance*math.cos(theta),y+distance*math.sin(theta),theta])
        return np.array([x+(math.sin(angle)-math.sin(theta))/curvature,
                         y+(-math.cos(angle)+math.cos(theta))/curvature,wrap(angle)])

    def solve(self,state,max_nodes=60000,max_seconds=90.,resolution=.13,length=.40,target=None,
              gear_cost=2.,steering_cost=.5,yaw_resolution=.055,target_direction=None,outside_angle_tolerance=.008,
              outside_position_tolerance=.16):
        if not math.isfinite(outside_position_tolerance) or outside_position_tolerance<=0:
            raise ValueError('Positive outside target position tolerance required')
        if not math.isfinite(outside_angle_tolerance) or outside_angle_tolerance<=0:
            raise ValueError('Positive outside target angle tolerance required')
        local=(state.pose()[:2]-self.goal[:2])@self.turn
        initial=np.r_[local,wrap(state.yaw-self.goal[2])]
        if not self.valid([initial])[0]:raise ValueError('Planner initial state is blocked')
        k=self.curvature_limit
        controls=[(direction,curvature) for direction in (-1,1) for curvature in (-k,0.,k)]
        def key(pose,direction):
            # A centimeter handoff target cannot use a 15cm terminal hash cell:
            # a cheaper nearby pose would otherwise discard the precise finish.
            refine=outside_goal and outside_position_tolerance<resolution/2 and np.linalg.norm(pose[:2]-target[:2])<.75
            cell=min(resolution,outside_position_tolerance/2) if refine else resolution
            angular=min(yaw_resolution,outside_angle_tolerance/2) if refine else yaw_resolution
            return (round(pose[0]/cell),round(pose[1]/cell),round(pose[2]/angular),direction,refine)
        target=np.zeros(3) if target is None else np.asarray(target,float)
        outside_goal=bool(np.linalg.norm(target[:2])>1.)
        def heuristic(p):return max(float(np.linalg.norm(p[:2]-target[:2])),abs(wrap(p[2]-target[2]))/k)
        nodes=[(initial,-1,-1,None,0.)];queue=[(heuristic(initial)*1.6,0)];costs={key(initial,-1):0.}
        begin=time.perf_counter();expanded=0;closest=heuristic(initial);closest_index=0
        while queue and expanded<max_nodes and time.perf_counter()-begin<max_seconds:
            _,index=heapq.heappop(queue);pose,direction,parent,command,cost=nodes[index]
            if cost>costs.get(key(pose,direction),float('inf'))+1e-9:continue
            expanded+=1;value_to_goal=heuristic(pose)
            if value_to_goal<closest:closest=value_to_goal;closest_index=index
            reached=(np.linalg.norm(pose[:2]-target[:2])<(.20 if not outside_goal else outside_position_tolerance)
                     and abs(wrap(pose[2]-target[2]))<(.07 if not outside_goal else outside_angle_tolerance))
            if reached and (target_direction is None or direction==target_direction) and (outside_goal or contained(self.bodies([pose])[0],self.bay,self.goal_margin+.015)):
                chain=[];cursor=index
                while nodes[cursor][2]>=0:
                    item=nodes[cursor];chain.append(dict(pose=item[0].tolist(),direction=item[1],curvature=item[3][1],distance=item[3][2]));cursor=item[2]
                chain.reverse()
                return dict(initial=initial.tolist(),segments=chain,expanded=expanded,seconds=time.perf_counter()-begin)
            fine=heuristic(pose)<2.5 or np.linalg.norm(pose[:2])<3.
            candidates=[(d,curvature,span) for span in ([length,.15,.075] if fine else [length]) for d,curvature in controls]
            paths=np.array([[self.advance(pose,d*span*f,curvature) for f in np.linspace(.1,1,10)] for d,curvature,span in candidates])
            free=self.valid(paths.reshape(-1,3)).reshape(len(candidates),-1).all(1)
            paint_cost=np.zeros(len(candidates))
            if self.paint_union is not None:
                # Paint is a cost only in this explicit mode. Physical obstacle
                # and full-body drivable-region tests above are never relaxed.
                bodies=self.bodies(paths.reshape(-1,3))@self.turn.T+self.goal[:2]
                contact=self.shapely.intersects(self.paint_union,self.shapely.polygons(bodies))
                paint_cost=20.*contact.reshape(len(candidates),-1).mean(1)
            for (d,curvature,span),path,okay,paint_penalty in zip(candidates,paths,free,paint_cost):
                if not okay:continue
                end=path[-1];extra=span*(1. if d<0 else 1.05)+(gear_cost if d!=direction else 0.)
                extra+=span*paint_penalty
                if command is not None and curvature!=command[1]:extra+=steering_cost
                value=cost+extra;identifier=key(end,d)
                if value>=costs.get(identifier,float('inf')):continue
                costs[identifier]=value;nodes.append((end,d,index,(d,curvature,span),value))
                heapq.heappush(queue,(value+1.6*heuristic(end),len(nodes)-1))
        chain=[];cursor=closest_index
        while nodes[cursor][2]>=0:
            item=nodes[cursor];chain.append(dict(pose=item[0].tolist(),direction=item[1],curvature=item[3][1],distance=item[3][2]));cursor=item[2]
        chain.reverse();end=nodes[closest_index][0]
        self.best_effort_plan=dict(initial=initial.tolist(),segments=chain,expanded=expanded,seconds=time.perf_counter()-begin,
            solver_converged=False,goal_position_error_m=float(np.linalg.norm(end[:2]-target[:2])),goal_angle_error_rad=abs(wrap(end[2]-target[2])))
        raise RuntimeError(f'No clean kinematic path: {expanded} nodes, closest heuristic {closest:.3f}, {time.perf_counter()-begin:.1f}s')


class PlannedParallelReference:
    """Training-only stopped-steering follower, using the ordinary 9 scalars.

    Bootstrap uses this as a teacher with no path supplied to its learned actor.
    The separate parallel_tracking hybrid exposes explicit runtime path features;
    its success must be reported as combined controller/residual performance.
    Every command passes through the Gym actuator and collision/success checks.
    """
    def __init__(self,vehicle,plan,side=1.,speed=.55,steering_tolerance=.004,stop_tolerance=.001,decision_dt=None,prefix_feedback=False):
        self.c=vehicle;self.side=side;self.speed=speed;self.tolerance=steering_tolerance
        self.stop_tolerance=stop_tolerance
        self.prefix_feedback=prefix_feedback
        self.dt=float(plan.get('decision_dt',.5) if decision_dt is None else decision_dt)
        if min(speed,steering_tolerance,stop_tolerance,self.dt)<=0 or side not in (-1,1):
            raise ValueError('Invalid planned follower parameters')
        maximum=math.tan(vehicle['max_steer'])/vehicle['wheelbase']
        if any(abs(s['curvature'])>maximum+1e-8 for s in plan['segments']):raise ValueError('Path exceeds steering limit')
        self.segments=[dict(pose=plan['initial'],direction=-1,curvature=0.,distance=0.)]
        for segment in plan['segments']:
            if (len(self.segments)>1 and segment['direction']==self.segments[-1]['direction']
                    and abs(segment['curvature']-self.segments[-1]['curvature'])<1e-9):
                self.segments[-1]=dict(segment,distance=self.segments[-1]['distance']+segment['distance'])
            else:self.segments.append(dict(segment))
        self.index=0;self.phase='steer'

    def snapshot(self):return dict(index=self.index,phase=self.phase)

    def restore(self,snapshot):self.index=snapshot['index'];self.phase=snapshot['phase']

    def remaining_distance(self,item,xy,heading):
        curvature=item['curvature'];direction=item['direction']
        if abs(curvature)>1e-9:return wrap(item['pose'][2]-heading)/curvature*direction
        axis=np.array([math.cos(item['pose'][2]),math.sin(item['pose'][2])])
        return float((np.asarray(item['pose'][:2])-xy)@axis)*direction

    def predict(self,obs,deterministic=True):
        difference=math.atan2(float(obs[2]),float(obs[3]))
        xy=-(np.asarray(obs[:2])*12.)@rotation(difference);xy[1]*=self.side
        heading=-difference*self.side;velocity=float(obs[6])*self.c['max_speed']
        steer=float(obs[7])*self.c['max_steer'];gear=1 if obs[8]>0 else -1
        stopped=abs(velocity)<self.stop_tolerance
        if self.index>=len(self.segments):
            return np.array([0.,-.12/self.c['max_speed'] if gear==1 else 0.],np.float32),None
        item=self.segments[self.index];curvature=item['curvature'];direction=item['direction']
        desired=math.atan(self.c['wheelbase']*curvature)*self.side;target_speed=0.
        if self.index==0 and self.prefix_feedback:
            correction=1.2*heading-.5*(xy[1]-item['pose'][1])
            desired=self.side*float(np.clip(correction,-self.c['max_steer']/2,self.c['max_steer']/2))
        if self.phase=='steer' and stopped and abs(desired-steer)<self.tolerance:self.phase='drive'
        if self.phase=='drive':
            remaining=self.remaining_distance(item,xy,heading)
            stopping=max(0.,velocity*direction)/self.c['speed_gain']
            # First-order velocity response: distance over the next command
            # interval plus subsequent braking is v/k + target_speed*dt.
            command=(remaining-stopping)/self.dt
            deadband=self.c.get('speed_deadband_mps',0.)+1e-5
            if command<deadband:
                if stopped and remaining>deadband*self.dt/2:target_speed=direction*deadband
                else:self.phase='brake'
            else:target_speed=direction*min(self.speed,command)
        if self.phase=='brake' and stopped:
            self.index+=1;self.phase='steer'
        return np.array([desired/self.c['max_steer'],target_speed/self.c['max_speed']],np.float32),None


def build_plan(config,bay_id='parallel_right_01',timeout=65.):
    """Reverse search from a valid final pose, not an internal training start."""
    import itertools
    from .env import ParkingEnv
    env=ParkingEnv(config)
    try:
        index=next(i for i,b in enumerate(config['layout']['bays']) if b['id']==bay_id)
        env.reset(seed=31000000,options=dict(bay_index=index))
        if env.bay['road_side']!=1 or abs(wrap(env.bay['yaw']))>1e-8:
            raise ValueError('Build the canonical right-side template, then mirror/rotate at collection')
        env.state.x,env.state.y=env.goal[:2]+rotation(env.goal[2])@[-.18,.04]
        env.state.yaw=env.goal[2]
        raw=ParallelPlanner(env,margin=.045).solve(env.state,max_nodes=120000,max_seconds=timeout,
            resolution=.045,yaw_resolution=.03,target=[8.5,2.8,0.],gear_cost=3.,steering_cost=1.)
        points=[raw['initial']]+[s['pose'] for s in raw['segments']];parts=[]
        for i in range(len(raw['segments'])-1,-1,-1):
            s=raw['segments'][i];parts.append(dict(pose=points[i],direction=-s['direction'],curvature=s['curvature'],distance=s['distance']))
        merged=[]
        for _,group in itertools.groupby(parts,lambda s:(s['direction'],s['curvature'])):
            a=list(group);merged.append(dict(a[-1],distance=sum(s['distance'] for s in a)))
        return dict(initial=points[-1],segments=merged,search_seconds=raw['seconds'],expanded=raw['expanded'],
            paint_margin_m=.045,decision_dt=config['simulation']['dt'],vehicle_config=config['vehicle'],
            source='Training-only kinematic path; physical replay required before use as demonstrations')
    finally:env.close()


def main():
    import argparse
    import json
    from pathlib import Path
    from .env import load_config
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--bay',default='parallel_right_01');parser.add_argument('--timeout',type=float,default=65.)
    args=parser.parse_args();out=Path(args.output)
    if out.exists():raise ValueError('Preserve existing path: use a new output')
    result=build_plan(load_config(args.config),args.bay,args.timeout)
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+'\n')
    print(dict(segments=len(result['segments']),search_seconds=result['search_seconds'],physical_replay_required=True))


if __name__=='__main__':main()

