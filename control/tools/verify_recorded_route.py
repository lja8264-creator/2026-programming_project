#!/usr/bin/env python3
"""ROS-free closed-loop replay of a saved global route; no actuator I/O."""
import argparse,json,math,time
from pathlib import Path
import numpy as np
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.follower_core import Follower
from morai_navigation.lattice_core import vehicle_samples
from morai_common.collision import collides


def simulate(route,pose,objects=(),max_steps=9000):
    root=Path(__file__).resolve().parents[1];cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    reference=np.asarray(route['points'],float);rows=json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text())
    road=LatticeRoad(rows,route['links']);selector=LocalRouteSelector(reference,road,cfg)
    pose=np.array(pose,float);progress=None;steer=0.;history=[];states=[];started=time.monotonic();finished=False;reason='STEP_LIMIT'
    for k in range(max_steps):
        if np.linalg.norm(reference[-1]-pose[:2])<.65:finished=True;reason='DESTINATION_REACHED';break
        if k%4==0:
            result=inspect_candidates(pose,objects,cfg,reference,progress=progress,reference_source='GLOBAL_PATH')
            selected=selector.update(result,pose,objects,k*.05,k//2);progress=result['reference']['station']
            if not states or states[-1]!=selected['state']:states.append(selected['state'])
            waiting=selected['path'] is None and selected['reason'].startswith('RETURN_PATH_CONFIRMATION')
            if selected['path'] is None and not waiting:
                reason=selected['reason'];history.append(dict(t=k*.05,pose=pose.tolist(),station=progress,reason=reason,
                    candidates=[{key:p.get(key) for key in ('index','state','offset_m','blocking_obstacle_ids','execution_reason')} for p in result['paths']]))
                break
            if not waiting:
                path=selected['path'];follower=Follower(np.c_[path['xy'],np.zeros(len(path['xy'])),np.full(len(path['xy']),route['map_id'])],30.,sign=1,curvature_lookahead=True)
                follower.steer=steer
        if waiting:target=0.;steer=0.
        else:
            speed,steer,stop=follower.command(pose,route['map_id'],.05)
            if stop:reason='FOLLOWER: '+follower.reason;break
            target=min(speed/3.6,selected['speed_mps'])
        pose[3]+=np.clip(target-pose[3],-.15,.05)
        pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*.05
        pose[2]+=pose[3]/2.7*math.tan(steer*math.radians(36.25))*.05
        if not road.contains(vehicle_samples(pose[None,:2],pose[None,2],cfg),pose[None,2]):reason='TRACKED_BODY_OUTSIDE_ROAD';break
        if collides(pose[None,:2],pose[None,2],objects,cfg):reason='TRACKED_BODY_COLLISION';break
        if k%20==0:history.append(dict(t=k*.05,pose=pose.tolist(),station=progress,state=selected['state']))
    return dict(synthetic_vehicle_only=True,ros_nodes=False,finished=finished,reason=reason,final_pose=pose.tolist(),states=states,
                runtime_s=time.monotonic()-started,history=history)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('route',type=Path);ap.add_argument('--pose',nargs=4,type=float)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--scene',type=Path)
    args=ap.parse_args();route=json.loads(args.route.read_text());objects=[]
    reference=np.asarray(route['points']);yaw=math.atan2(*(reference[1]-reference[0])[::-1])
    pose=args.pose or [*reference[0],yaw,0.]
    if args.scene:
        scene=json.loads(args.scene.read_text());pose=args.pose or scene['pose']
        objects=[{k:np.asarray(v,float) if k in ('center','size','polygon','velocity') else v for k,v in o.items()} for o in scene['objects']]
    result=simulate(route,pose,objects)
    args.output.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='history'}))
    raise SystemExit(0 if result['finished'] else 1)


if __name__=='__main__':main()
