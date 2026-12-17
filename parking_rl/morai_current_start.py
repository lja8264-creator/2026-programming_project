"""Search and physically replay a path from a recorded MORAI pose, offline only."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .geometry import rotation,wrap
from .hierarchy import FrozenRear,HandoffGate,relative_pose
from .learning import write_json
from .morai_commission import verify_snapshot,compare_paint
from .parallel_planner import ParallelPlanner,PlannedParallelReference


def setup_only(spec):return spec.get('control_strategy')=='positioning_then_ppo'


def approach_planner(env,spec,paint_mode='penalize'):
    return ParallelPlanner(env,paint_mode=paint_mode,margin=spec.get('approach_clearance_margin_m',.025),
        curvature_scale=spec.get('path_curvature_scale',1.),forbidden_areas=[env.bay['polygon']] if setup_only(spec) else None)


def setup_outside_bay(env):
    from shapely.geometry import Polygon
    from .model import footprint
    return not Polygon(footprint(env.state,env.c)).intersects(Polygon(env.bay['polygon']))


def snapshot_start(snapshot,config):
    state=snapshot['topics']['/vehicle/state'];tel=snapshot['topics']['/vehicle/parking_telemetry']
    if state['frame']!=config['layout']['world_frame'] or state['map_id']!=1 or state['status']!=1:
        raise ValueError('Snapshot frame/map/status invalid')
    if not 0<=state['age_s']<=.3 or not math.isfinite(state['speed_mps']) or abs(state['speed_mps'])>.025:raise ValueError('Snapshot must show a fresh stopped vehicle')
    if tel['map_id']!=state['map_id'] or tel['frame_id']!=state['frame'] or abs(tel['stamp_sec']-state['stamp'])>.1:
        raise ValueError('Snapshot state and gear/steering feedback do not align')
    if not math.isfinite(tel['front_steer_angle_deg_raw']):raise ValueError('Invalid measured steering')
    if tel['gear'] not in (1,2,4):raise ValueError('Unsupported measured initial gear')
    q=np.asarray(state['quaternion'],float)
    if not np.isfinite(q).all() or not .99<=float(q@q)<=1.01:raise ValueError('Invalid quaternion')
    yaw=math.atan2(2*(q[3]*q[2]+q[0]*q[1]),1-2*(q[1]**2+q[2]**2))
    local=(np.asarray(state['position'][:2])-config['layout']['world_origin'])@rotation(config['layout']['world_yaw'])
    if not np.isfinite(local).all():raise ValueError('Invalid reported position')
    # P is retained as evidence. D below is an explicit planned initialization
    # AFTER a future acknowledged, stopped gear shift, never a fabricated state.
    return dict(x=float(local[0]),y=float(local[1]),yaw=wrap(yaw-config['layout']['world_yaw']),speed=0.,steer=0.,gear=1),dict(
        reported_wire_gear=tel['gear'],reported_steer_deg=tel['front_steer_angle_deg_raw'],
        planned_initialization='Stopped, centered front wheels, acknowledged D; no real initialization performed')


def validate_cached_plan(plan,env,planner,obs):
    if plan.get('vehicle_config')!=env.c:raise ValueError('Cached path vehicle dynamics differs')
    from .response_reference import reference_observation
    pose=relative_pose(reference_observation(env.estimate,obs))
    if np.linalg.norm(pose[:2]-plan['initial'][:2])>1e-5 or abs(wrap(pose[2]-plan['initial'][2]))>1e-5:
        raise ValueError('Cached path initial pose differs; replan')
    previous=np.asarray(plan['initial'],float)
    for item in plan['segments']:
        if abs(item['curvature'])>planner.curvature_limit+1e-9:raise ValueError('Cached path exceeds planning curvature allowance')
        count=max(10,math.ceil(item['distance']/.02))
        poses=np.array([planner.advance(previous,item['direction']*item['distance']*f,item['curvature']) for f in np.linspace(0.,1.,count+1)])
        endpoint=np.asarray(item['pose'])
        if np.linalg.norm(poses[-1,:2]-endpoint[:2])>1e-5 or abs(wrap(poses[-1,2]-endpoint[2]))>1e-5 or not planner.valid(poses).all():
            raise ValueError('Cached path continuity or static collision check failed')
        previous=endpoint


def run(spec_path,snapshot_path,output,timeout=45.,paint_mode='hard',resolution=.08,yaw_resolution=.02,gear_cost=2.,plan_path=None):
    root=Path(output)
    if root.exists():raise ValueError('Preserve planning evidence: use a new output')
    root.mkdir(parents=True);begin=time.perf_counter();spec=yaml.safe_load(Path(spec_path).read_text())
    verify_snapshot(Path(spec['rear_model']).parent);config=load_config(spec['scene_config'])
    snapshot=json.loads(Path(snapshot_path).read_text());alignment=compare_paint(config,snapshot)
    report=dict(command_transmission=False,active_ready=False,scope='One recorded stopped pose; static map search and response-surrogate replay, not MORAI parking',
        snapshot_sha256=hashlib.sha256(Path(snapshot_path).read_bytes()).hexdigest(),spec=spec,map_alignment=alignment,status='starting')
    env=None;rear=None
    try:
        if not alignment['geometry_matches']:raise ValueError('Live paint and saved scene differ')
        state,initialization=snapshot_start(snapshot,config);report.update(initial=state,initialization=initialization)
        grid=json.loads(Path(spec['handoff_grid']).read_text());bank=json.loads(Path(spec['bank']).read_text())
        if grid['clean_successes']!=54 or grid['attempts']!=54 or grid['scene_sha256']!=hashlib.sha256(Path(spec['scene_config']).read_bytes()).hexdigest() or grid['source_bank_sha256']!=hashlib.sha256(Path(spec['bank']).read_bytes()).hexdigest():
            raise ValueError('Handoff grid or scene differs')
        index=next(i for i,b in enumerate(config['layout']['bays']) if b['id']==bank['target_id'])
        options=dict(stage=3,bay_index=index,state=state,start_kind='explicit');env=ParkingEnv(config)
        obs,info=env.reset(seed=990001,options=options);rear=FrozenRear(spec['rear_model'],config)
        if rear.identity!=grid['rear_identity']:raise ValueError('Rear policy differs from tested grid')
        from .response_reference import reference_observation
        report.update(initial_goal_relative_pose=relative_pose(reference_observation(env.estimate,obs)).tolist(),target_id=bank['target_id'])
        report['search_parameters']=dict(timeout_s=timeout,paint_mode=paint_mode,resolution_m=resolution,yaw_resolution_rad=yaw_resolution,gear_cost=gear_cost)
        clearance=spec.get('approach_clearance_margin_m',.025)
        if not math.isfinite(clearance) or not .025<=clearance<=.5:raise ValueError('Invalid approach clearance reserve')
        planner=approach_planner(env,spec,paint_mode)
        direct=setup_only(spec) and HandoffGate(bank,env.c).contains(obs,bank['target_id'])
        if direct:
            initial=relative_pose(reference_observation(env.estimate,obs)).tolist()
            plan=dict(initial=initial,segments=[dict(pose=initial,direction=1,curvature=0.,distance=0.)],
                expanded=0,seconds=0.,vehicle_config=config['vehicle'],direct_ppo_entry=True)
            validate_cached_plan(plan,env,planner,obs)
            report['initial_entry_mode']='direct_ppo'
        elif plan_path:
            plan=json.loads(Path(plan_path).read_text());validate_cached_plan(plan,env,planner,obs)
            endpoint=np.asarray(plan['segments'][-1]['pose']);target=np.asarray(bank['local_pose'])
            if np.linalg.norm(endpoint[:2]-target[:2])>.025 or abs(wrap(endpoint[2]-target[2]))>bank['yaw_tolerance_rad']/2:raise ValueError('Cached path handoff target differs')
            report['reused_plan_sha256']=hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()
        else:
            final_direction=spec.get('handoff_final_direction',-1)
            if final_direction not in (-1,1,None):raise ValueError('Invalid handoff direction')
            try:
                plan=planner.solve(env.state,max_seconds=timeout,target=bank['local_pose'],target_direction=final_direction,
                    outside_position_tolerance=.025,outside_angle_tolerance=bank['yaw_tolerance_rad']/2,resolution=resolution,length=.4,yaw_resolution=yaw_resolution,gear_cost=gear_cost)
            except RuntimeError:
                candidate=getattr(planner,'best_effort_plan',None)
                if not spec.get('physically_test_near_goal_candidate',False) or candidate is None or not candidate['segments'] or candidate['goal_position_error_m']>.08 or candidate['goal_angle_error_rad']>bank['yaw_tolerance_rad']:
                    raise
                # Not a solved/accepted path. Only subsequent actual Gym success,
                # stopped handoff and zero line crossings can accept this trial.
                plan=candidate;report['search_budget_candidate']=True
        report.update(status='kinematic_path_found',direct_ppo_entry=direct,search_seconds=0. if plan_path else plan['seconds'],expanded=0 if plan_path else plan['expanded'])
        if plan_path and not direct:report.update(source_search_seconds=plan['seconds'],source_expanded=plan['expanded'])
        plan.update(vehicle_config=config['vehicle'],scope='New known-path candidate for the recorded MORAI pose only')
        write_json(root/'plan.json',plan)
        proxy=copy.deepcopy(env.c);proxy['speed_gain']=spec['stopping_proxy_gain']
        if 'reference_feedback' in spec:
            from .response_reference import ResponseReference
            ref=ResponseReference(proxy,plan,speed=spec['reference_speed_mps'],decision_dt=env.sim['dt'],feedback=spec['reference_feedback'],handoff=bank)
        else:ref=PlannedParallelReference(proxy,plan,speed=spec['reference_speed_mps'],decision_dt=env.sim['dt'])
        ref.segments[0]['direction']=1;gate=HandoffGate(bank,env.c);switched=False;trace=[]
        base_map_margin=env.drivable.margin if env.drivable is not None else None
        # A new commissioning spec reserves tracking error during nominal
        # approach replay only. The measured live guard keeps the original map.
        if env.drivable is not None and 'approach_clearance_margin_m' in spec:
            env.drivable.margin=base_map_margin+clearance
        while not env.done:
            using_ppo=switched
            if not switched and setup_only(spec) and not setup_outside_bay(env):raise ValueError('SETUP_ENTERED_PARKING_BAY')
            action=rear.predict(obs) if switched else np.zeros(2,np.float32) if direct else ref.predict(reference_observation(env.estimate,obs))[0]
            if 'speed_cap_mps' in spec:
                cap=float(spec['speed_cap_mps'])
                if not math.isfinite(cap) or not 0<cap<=env.c['max_speed']:raise ValueError('Invalid experimental speed cap')
                action=np.asarray(action,np.float32).copy();action[1]=np.clip(action[1],-cap/env.c['max_speed'],cap/env.c['max_speed'])
            obs,reward,t,u,info=env.step(action)
            trace.append(dict(action=action.tolist(),state=info['state'],time=info['elapsed'],reward=reward,terms=info['reward_terms'],controller='ppo' if using_ppo else 'setup'))
            if not using_ppo and setup_only(spec) and not setup_outside_bay(env):raise ValueError('SETUP_ENTERED_PARKING_BAY')
            if not switched and not(t or u) and gate.update(obs,info['target_id'],env.sim['dt']):
                switched=True
                if env.drivable is not None:env.drivable.margin=base_map_margin
        report.update(status='physically_replayed',handed_off=switched,
            setup_decisions=sum(s['controller']=='setup' for s in trace),ppo_decisions=sum(s['controller']=='ppo' for s in trace),
            physical_connected_success=switched and info['reason']=='success',
            deployment_accepted=switched and info['reason']=='success' and (not spec.get('require_zero_paint',True) or info['line_crossings']==0),
            clean_connected_success=switched and info['reason']=='success' and info['line_crossings']==0,
            paint_acceptance='strict_zero' if spec.get('require_zero_paint',True) else 'penalize_and_report',
            paint_reward_total=sum(s['terms'].get('line_entry',0.)+s['terms'].get('line_contact',0.) for s in trace),
            result={k:info[k] for k in ['reason','elapsed','position_error','angle_error','gear_switches','line_crossings']})
        write_json(root/'trajectory.json',dict(format=1,config=config,seed=990001,options=options,initial=env.initial_state,steps=trace))
    except (ValueError,RuntimeError,KeyError,StopIteration) as exc:report.update(status='failed_or_unverified',error=str(exc))
    finally:
        if env is not None:env.close()
        if rear is not None:rear.close()
        report['wall_seconds']=time.perf_counter()-begin;write_json(root/'report.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('spec','snapshot','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--timeout',type=float,default=45.);p.add_argument('--paint-mode',choices=['hard','penalize'],default='hard')
    p.add_argument('--resolution',type=float,default=.08);p.add_argument('--yaw-resolution',type=float,default=.02);p.add_argument('--gear-cost',type=float,default=2.)
    p.add_argument('--plan',help='Reuse only after exact initial pose, dynamics, continuity and static collision checks')
    a=p.parse_args()
    print(json.dumps(run(a.spec,a.snapshot,a.output,a.timeout,a.paint_mode,a.resolution,a.yaw_resolution,a.gear_cost,a.plan),indent=2))


if __name__=='__main__':main()
