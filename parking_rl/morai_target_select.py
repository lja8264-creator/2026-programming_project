"""Select an independently checked mapped bay and validate approach offline.

Occupancy is screening of observed objects, not certification of invisible free
space. The live driver must revalidate all fresh inputs before and while moving.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .geometry import contained,rotation,wrap
from .model import footprint
from .learning import write_json
from .morai_current_start import snapshot_start,run as replay,approach_planner,setup_only
from .morai_commission import compare_paint
from .morai_targets import DEFAULT_CATALOG,read_catalog
from .morai_connector import connect
from .parallel_planner import ParallelPlanner


def snapshot_objects(snapshot):
    obj=snapshot.get('topics',{}).get('/safety/current_obstacles')
    if obj is None or not obj.get('valid') or not 0<=obj.get('age_s',1e9)<=.4:
        raise ValueError('Fresh canonical occupancy snapshot required; use --with-obstacles')
    if obj.get('frame')!='mgeo_local' or obj.get('map_id')!=1:raise ValueError('Occupancy frame/map mismatch')
    state=snapshot['topics']['/vehicle/state']
    if abs(obj['stamp']-state['stamp'])>.4:raise ValueError('Pose and occupancy capture do not align')
    if len(obj['objects'])>200:raise ValueError('Occupancy overload')
    objects=[]
    for raw in obj['objects']:
        item=dict(raw)
        for field,shape in [('center',(3,)),('size',(3,)),('velocity',(2,))]:
            value=np.asarray(item[field],float)
            if value.shape!=shape or not np.isfinite(value).all():raise ValueError('Invalid occupancy '+field)
            item[field]=value
        polygon=np.asarray(item['polygon'],float)
        if polygon.ndim!=2 or polygon.shape[1]!=2 or not 3<=len(polygon)<=1024 or not np.isfinite(polygon).all() or np.any(item['size']<0):raise ValueError('Invalid occupancy polygon or size')
        if not math.isfinite(item['yaw']):raise ValueError('Invalid occupancy yaw')
        for field in ['extra_padding','velocity_uncertainty']:
            if not math.isfinite(item.get(field,0.)) or item.get(field,0.)<0:raise ValueError('Invalid occupancy uncertainty')
        if not math.isfinite(item.get('turn_rate',0.)):raise ValueError('Invalid occupancy turn rate')
        item['polygon']=polygon;objects.append(item)
    return objects


def occupied(env,poses,objects):
    from morai_common.collision import collision_mask
    layout=env.config['layout'];poses=np.asarray(poses,float)
    xy=poses[:,:2]@rotation(layout['world_yaw']).T+layout['world_origin'];yaw=poses[:,2]+layout['world_yaw']
    envelope=SimpleNamespace(front=env.c['front'],rear=env.c['rear'],half_width=env.c['width']/2,margin=.1,step=.02,continuous_polygon_sweep=True)
    return bool(collision_mask(xy,yaw,objects,envelope).any())


def ranked_targets(specs,state,target):
    if target!='auto':
        if target not in specs:raise ValueError('Target is unknown or did not pass its 2D policy grid: '+target)
        return [target]
    def distance(key):
        c=load_config(specs[key]['scene_config']);bay=next(b for b in c['layout']['bays'] if b['id']==key)
        return float(np.hypot(state['x']-bay['x'],state['y']-bay['y']))
    return sorted(specs,key=lambda key:(distance(key),key))


def check_departure(env):
    """Do not disguise paint already under the car as a planning failure."""
    hits=env.paint.contact_ids(footprint(env.state,env.c))
    if hits:raise ValueError('START_ON_PAINT: 현재 차체가 주차선과 겹칩니다 (선 ID '+','.join(map(str,hits))+'). 주차장 통로의 선 없는 위치에 P로 정차한 뒤 다시 실행하세요. 목표 칸 지정은 정상입니다.')


def select(catalog,snapshot_path,output,target='auto',connector_seconds=15.,strict_paint=False):
    root=Path(output)
    if root.exists():raise ValueError('Preserve selection evidence: use a new output')
    root.mkdir(parents=True);result=dict(status='blocked',target_requested=target,attempts=[],command_transmission=False,
        scope='Mapped targets and observed occupancy; no camera-based vacancy decision or MORAI success claim')
    try:
        specs=read_catalog(catalog)
        if not specs:raise ValueError('No bay passed policy validation')
        snapshot=json.loads(Path(snapshot_path).read_text());objects=snapshot_objects(snapshot)
        first_config=load_config(next(iter(specs.values()))['scene_config']);state,_=snapshot_start(snapshot,first_config)
        for key in ranked_targets(specs,state,target):
            env=None;attempt=dict(target_id=key);result['attempts'].append(attempt)
            try:
                spec=dict(specs[key],require_zero_paint=bool(strict_paint),approach_clearance_margin_m=.20);config=load_config(spec['scene_config'])
                if not compare_paint(config,snapshot)['geometry_matches']:raise ValueError('Map differs from validated target')
                state,_=snapshot_start(snapshot,config);bank=json.loads(Path(spec['bank']).read_text())
                index=next(i for i,b in enumerate(config['layout']['bays']) if b['id']==key)
                env=ParkingEnv(config)
                try:env.reset(options=dict(stage=3,bay_index=index,state=state))
                except ValueError as exc:raise ValueError('START_OUTSIDE_AISLE: 차체 전체를 주차장 통로 안에 놓고 P로 정차하세요. 다른 칸 안에서 출차하는 동작은 아직 지원하지 않습니다.') from exc
                position,angle=env.errors();margin=env.sim['containment_margin']+env.bay.get('boundary_line_width',0.)/2
                if contained(footprint(env.state,env.c),env.bay,margin) and position<=env.sim['success_position'] and angle<=env.sim['success_angle']:
                    attempt['status']='already_parked';result.update(status='already_parked',target_id=key)
                    write_json(root/'already_parked.json',dict(target_id=key,vehicle_commands_sent=False));break
                hits=env.paint.contact_ids(footprint(env.state,env.c));attempt['initial_paint_ids']=hits
                if strict_paint:check_departure(env)
                if occupied(env,[env.goal],objects):raise ValueError('Observed obstacle overlaps target footprint')
                work=root/key;work.mkdir();(work/'spec.yaml').write_text(yaml.safe_dump(spec,sort_keys=False))
                planner=approach_planner(env,spec)
                initial=np.r_[(env.state.pose()[:2]-env.goal[:2])@planner.turn,wrap(env.state.yaw-env.goal[2])]
                attempt['routes']=[];chosen=False
                from .hierarchy import HandoffGate
                direct=setup_only(spec) and HandoffGate(bank,env.c).contains(env.observation(),key)
                for seed in [8172,2026]:
                    try:
                        if direct:plan=dict(initial=initial.tolist(),segments=[dict(pose=initial.tolist(),direction=1,curvature=0.,distance=0.)],expanded=0,seconds=0.,vehicle_config=env.c,direct_ppo_entry=True)
                        else:plan=connect(planner,initial,bank['local_pose'],maximum_seconds=connector_seconds,random_seed=seed)
                    except RuntimeError as exc:
                        attempt['routes'].append(dict(seed=seed,reason=str(exc)));continue
                    alternatives=plan.pop('alternatives',[])
                    for candidate in [plan,*alternatives]:
                        route=work/f'route_{len(attempt["routes"]):02d}';route.mkdir();write_json(route/'connector.json',candidate)
                        print(f'목표 {key}: 경로 후보 {len(attempt["routes"])+1} 검증 중',flush=True)
                        report=replay(work/'spec.yaml',snapshot_path,route/'replay',paint_mode='penalize',plan_path=route/'connector.json')
                        note=dict(seed=seed,report=str(route/'replay/report.json'),result=report.get('result'),error=report.get('error'))
                        attempt['routes'].append(note)
                        if not (report.get('clean_connected_success') or report.get('deployment_accepted')):
                            note['status']='rejected';continue
                        trajectory=route/'replay/trajectory.json';record=json.loads(trajectory.read_text())
                        poses=np.array([[s['state'][k] for k in ('x','y','yaw')] for s in record['steps']])
                        if occupied(env,np.vstack([env.state.pose(),poses]),objects):
                            note.update(status='rejected',error='Observed obstacle overlaps validated path');continue
                        note['status']='ready';attempt.update(status='ready',result=report['result'],paint_reward_total=report.get('paint_reward_total'))
                        result.update(status='ready',target_id=key,report=str(route/'replay/report.json'),trajectory=str(trajectory))
                        (root/'selected_report.txt').write_text(result['report']+'\n');(root/'selected_trajectory.txt').write_text(result['trajectory']+'\n')
                        chosen=True;break
                    if chosen:break
                if chosen:break
                if setup_only(spec) and attempt['routes'] and all('report' not in r for r in attempt['routes']):
                    raise ValueError('NO_SETUP_ROUTE: 현재 자세에서 칸 밖 PPO 시작 자세까지 알고리즘 경로를 찾지 못했습니다. PPO 주차는 아직 실행하지 않았습니다. 목표 칸은 유지하며 차량 명령은 보내지 않습니다.')
                raise ValueError('NO_CLEAN_ROUTE: 지정한 칸까지 검증을 통과한 경로를 찾지 못했습니다. 칸 지정은 유지되며 차량 명령은 보내지 않습니다.')
            except (ValueError,RuntimeError) as exc:attempt.update(status='rejected',reason=str(exc))
            finally:
                if env is not None:env.close()
    except (ValueError,KeyError) as exc:result['error']=str(exc)
    write_json(root/'selection.json',result);return result


def main():
    from .ppo_setup import SETUP_CATALOG
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',default=SETUP_CATALOG);p.add_argument('--target',default='auto')
    p.add_argument('--snapshot',required=True);p.add_argument('--output',required=True);p.add_argument('--connector-seconds',type=float,default=15.)
    p.add_argument('--strict-paint',action='store_true',help='Require zero paint contacts instead of the existing reward penalty')
    a=p.parse_args();result=select(a.catalog,a.snapshot,a.output,a.target,a.connector_seconds,a.strict_paint);print(json.dumps(result,indent=2,ensure_ascii=False))
    if result['status']=='blocked':
        import sys
        reason=result.get('error') or (result['attempts'][-1].get('reason') if result['attempts'] else 'No eligible bay')
        print('실행 차단: '+str(reason),file=sys.stderr)
        raise SystemExit(2)


if __name__=='__main__':main()
