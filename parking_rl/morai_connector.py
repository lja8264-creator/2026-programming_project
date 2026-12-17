"""Offline exact arc/straight/arc connection for a recorded stopped pose.

This is a geometric candidate generator, not a policy. Every candidate is
sampled at <=2cm against full-body static constraints and requires Gym replay
and a fresh live occupancy preflight before any MORAI command.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .geometry import wrap
from .morai_current_start import snapshot_start,approach_planner
from .parallel_planner import ParallelPlanner
from .learning import write_json


def connect(planner,initial,target,maximum_seconds=15.,random_seed=8172,max_candidates=6):
    from scipy.optimize import least_squares
    begin=time.monotonic();initial=np.asarray(initial);target=np.asarray(target)
    candidates=[];tried=0;distance=float(np.linalg.norm(target[:2]-initial[:2]));limit=planner.curvature_limit
    def endpoint(lengths,curvatures):
        p=initial.copy()
        for length,k in zip(lengths,curvatures):p=planner.advance(p,length,k)
        return p
    patterns=[]
    for k1,k3 in itertools.product([-limit,limit],repeat=2):
        patterns.extend([[k1,0.,k3],[k1,-k1,k3],[k1,0.,k3,0.],[k1,0.,-k1,0.,k3]])
    rng=np.random.default_rng(random_seed)
    for curvatures in patterns:
        seeds=[np.array([angle1/limit,direction*max(1.,distance),angle3/limit]) for direction,angle1,angle3 in itertools.product([-1,1],[-2.,0.,2.],[-2.,0.,2.])] if len(curvatures)==3 and curvatures[1]==0 else [rng.uniform(-5.,5.,len(curvatures)) for _ in range(24)]
        bounds=np.array([math.pi/limit if k else 40. for k in curvatures])
        for seed in seeds:
            if time.monotonic()-begin>maximum_seconds:break
            tried+=1
            def error(lengths):
                p=endpoint(lengths,curvatures)
                return np.r_[p[:2]-target[:2],wrap(p[2]-target[2])/limit]
            fit=least_squares(error,seed,bounds=(-bounds,bounds),max_nfev=120,ftol=1e-9,xtol=1e-9,gtol=1e-9)
            if np.linalg.norm(error(fit.x))>1e-5:continue
            p=initial.copy();segments=[];sampled=[]
            for length,k in zip(fit.x,curvatures):
                if abs(length)<1e-5:continue
                direction=1 if length>0 else -1
                count=max(1,math.ceil(abs(length)/.02))
                path=np.array([planner.advance(p,length*f,k) for f in np.linspace(0.,1.,count+1)])
                if not planner.valid(path).all():break
                sampled.extend(path);p=path[-1]
                segments.append(dict(pose=p.tolist(),direction=direction,curvature=float(k),distance=float(abs(length))))
            else:
                if not segments:continue
                paint=0.
                if planner.paint_union is not None:
                    bodies=planner.bodies(np.asarray(sampled))@planner.turn.T+planner.goal[:2]
                    paint=float(planner.shapely.intersects(planner.paint_union,planner.shapely.polygons(bodies)).mean())
                switches=sum(a['direction']!=b['direction'] for a,b in zip(segments,segments[1:]))
                cost=sum(s['distance'] for s in segments)+2.*switches+20.*paint
                candidates.append((paint,cost,segments))
    if not candidates:raise RuntimeError(f'No collision-free exact connector among {tried} fits')
    unique=[];seen=set()
    for paint,cost,segments in sorted(candidates,key=lambda item:(item[0]>0,item[1])):
        key=tuple((s['direction'],round(s['curvature'],6),round(s['distance'],3)) for s in segments)
        if key in seen:continue
        seen.add(key)
        unique.append(dict(initial=initial.tolist(),segments=segments,expanded=tried,seconds=time.monotonic()-begin,
                    geometric_candidates=len(candidates),connector_cost=cost,paint_contact_fraction=paint,
                    vehicle_config=planner.c,random_seed=random_seed,
                    scope='Offline geometric connector only; physical replay and live preflight required'))
        if len(unique)>=max_candidates:break
    result=unique[0];result['alternatives']=unique[1:];return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['spec','snapshot','output']:p.add_argument('--'+k,required=True)
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise ValueError('Use a new output path')
    spec=yaml.safe_load(Path(a.spec).read_text());c=load_config(spec['scene_config']);snapshot=json.loads(Path(a.snapshot).read_text());state,_=snapshot_start(snapshot,c)
    bank=json.loads(Path(spec['bank']).read_text());idx=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==bank['target_id']);env=ParkingEnv(c)
    try:
        env.reset(options=dict(stage=3,bay_index=idx,state=state))
        planner=approach_planner(env,spec)
        initial=np.r_[(env.state.pose()[:2]-env.goal[:2])@planner.turn,wrap(env.state.yaw-env.goal[2])]
        plan=connect(planner,initial,bank['local_pose']);write_json(out,plan)
        print(json.dumps(dict(output=str(out),length=sum(s['distance'] for s in plan['segments']),segments=len(plan['segments']),seconds=plan['seconds'])))
    finally:env.close()


if __name__=='__main__':main()
