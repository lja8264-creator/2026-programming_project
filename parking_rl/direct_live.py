"""Guarded MORAI commissioning of a frozen PPO, without a path controller.

An unsuccessful offline task replay is explicitly preserved. This mode permits
an experimental simulator attempt, not a certified deployment or a success claim.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import numpy as np
import yaml
from .direct_ppo import latest_bundle
from .env import ParkingEnv,load_config
from .geometry import rotation,wrap
from .hierarchy import FrozenRear
from .learning import write_json,fingerprint
from .action_codec import encode
from .model import State,footprint
from .morai_commission import compare_paint,verify_snapshot
from .morai_current_start import snapshot_start
from .trial_core import TrialController
from .maneuver_speed import live_command_limit


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def map_region_veto(config):
    enabled=config.get('direct_ppo',{}).get('live_map_region_veto',True)
    if not isinstance(enabled,bool):raise ValueError('live_map_region_veto must be boolean')
    return enabled


def live_speed_deadband(config):
    trained=config['vehicle'].get('speed_deadband_mps',0.)
    band=config.get('direct_ppo',{}).get('live_speed_deadband_mps',trained)
    if not isinstance(band,(int,float)) or not math.isfinite(band) or not 0<=band<=trained:
        raise ValueError('Invalid live speed deadband override')
    return float(band)


class LiveParkingEnv(ParkingEnv):
    """Measured-state adapter. Training geometry/observations remain untouched."""
    def reset(self,**kwargs):
        result=super().reset(**kwargs)
        if live_speed_deadband(self.config)!=self.c.get('speed_deadband_mps',0.):
            from .model import Actuator
            vehicle=copy.deepcopy(self.c);vehicle['speed_deadband_mps']=live_speed_deadband(self.config)
            self.actuator=Actuator(vehicle)
        return result

    def _outside(self):
        if map_region_veto(self.config):return super()._outside()
        body=footprint(self.state,self.c);x0,x1,y0,y1=self.sim['bounds']
        return bool(np.any(body[:,0]<x0) or np.any(body[:,0]>x1)
                    or np.any(body[:,1]<y0) or np.any(body[:,1]>y1))

    def _motion_outside(self,body,padding):
        return super()._motion_outside(body,padding) if map_region_veto(self.config) else False


def direct_snapshot_start(data,config):
    state,initialization=snapshot_start(data,config)
    telemetry=data['topics']['/vehicle/parking_telemetry']
    steer=math.radians(telemetry['front_steer_angle_deg_raw'])
    if not math.isfinite(steer) or abs(steer)>config['vehicle']['max_steer']+.02:
        raise ValueError('Measured initial steering outside vehicle limits')
    state.update(steer=float(np.clip(steer,-config['vehicle']['max_steer'],config['vehicle']['max_steer'])),
                 speed=float(data['topics']['/vehicle/state']['speed_mps']))
    if telemetry['gear'] in (2,4):
        state['gear']=-1 if telemetry['gear']==2 else 1
        initialization['planned_initialization']='Measured stopped D/R and front wheel angle; no centering or gear initialization assumed'
    else:
        initialization['planned_initialization']='Offline schema reset uses D for P; live measured P is encoded as zero and motion waits for real gear acknowledgement'
    initialization.update(offline_reset_gear=state['gear'],
        offline_reset_note='Measured D/R retained; P-only offline D placeholder is never used as actual feedback')
    return state,initialization


def validate_start_admission(config,state):
    gate=config.get('direct_ppo',{}).get('start_admission')
    if gate is None:return
    center=np.asarray(gate['center'],float)
    distance=float(gate['position_tolerance_m']);angle=float(gate['yaw_tolerance_rad'])
    if center.shape!=(3,) or not np.isfinite(center).all() or not 0<distance<=.5 or not 0<angle<=.2:
        raise ValueError('INVALID_PPO_START_ADMISSION')
    if (np.linalg.norm([state['x']-center[0],state['y']-center[1]])>distance
            or abs(wrap(state['yaw']-center[2]))>angle):
        raise ValueError('PPO_OUTSIDE_VALIDATED_START_REGION')


def prepare(config,bundle,snapshot,target,output,speed_cap=None,online=False,keep_actor=False):
    from .policy_deployment import resolve_deployment
    config,bundle=resolve_deployment(config,bundle,target)
    root=Path(output)
    if root.exists():raise ValueError('Use a new commissioning directory')
    c=load_config(config)
    if speed_cap is None:speed_cap=c['simulation'].get('command_speed_cap_mps',.25)
    if not math.isfinite(speed_cap) or not 0<speed_cap<=live_command_limit(c):
        raise ValueError('PPO trial command cap exceeds the configured profile limit')
    allowed=c.get('direct_ppo',{}).get('target_ids')
    if allowed is not None and target not in allowed:
        bay=next((b for b in c['layout']['bays'] if b['id']==target),{})
        raise ValueError('Target unavailable: '+target+' / '+bay.get('catalog_reason','not in the policy target list'))
    data=json.loads(Path(snapshot).read_text())
    trained_cap=c['simulation'].get('command_speed_cap_mps')
    if trained_cap is not None and speed_cap!=trained_cap:raise ValueError('Runtime command speed cap differs from training')
    if not compare_paint(c,data)['geometry_matches']:raise ValueError('Observed map differs')
    state,initialization=direct_snapshot_start(data,c)
    validate_start_admission(c,state)
    index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==target)
    chosen=latest_bundle(bundle);policy=root/'deployment/policy';policy.mkdir(parents=True)
    if fingerprint(load_config(chosen/'config.yaml'))!=fingerprint(c):raise ValueError('Runtime PPO observation/action contract differs from trained policy')
    files=['model.zip','config.yaml','metadata.json','vecnormalize.pkl']
    for name in files:shutil.copy2(chosen/name,policy/name)
    write_json(policy.parent/'manifest.json',dict(source=str(chosen),files={name:sha(policy/name) for name in files}))
    scene=root/'scene.yaml';scene.write_text(yaml.dump(c,Dumper=getattr(yaml,'CSafeDumper',yaml.SafeDumper),sort_keys=False))
    env=LiveParkingEnv(c);actor=FrozenRear(policy,c)
    options=dict(stage=3,bay_index=index,state=state,start_kind='ppo_only_live_trial')
    trace=[];retained=False
    try:
        required=c.get('direct_ppo',{}).get('required_observation_inputs')
        if required is not None and actor.size!=required:raise ValueError('Policy does not consume required boundary observations')
        obs,info=env.reset(seed=76060001,options=options)
        if online:
            # Schema/inference check only. No simulated drive or invented reward.
            action=actor.predict(obs).copy()
            if not np.isfinite(action).all():raise ValueError('INVALID_POLICY_ACTION')
            trace.append(dict(action=action.tolist(),state=state,time=0.,controller='ppo',inference_only=True))
        while not online and not env.done:
            action=actor.predict(obs).copy()
            obs,reward,_,_,info=env.step(action)
            trace.append(dict(action=action.tolist(),state=info['state'],time=info['elapsed'],reward=reward,
                terms=info['reward_terms'],controller='ppo'))
        trajectory=root/'trajectory.json'
        write_json(trajectory,dict(format=1,config=c,seed=76060001,options=options,initial=state,steps=trace))
        report=dict(status='ppo_only_experimental_replayed',command_transmission=False,
            deployment_accepted=False,expected_task_failure=None if online else info['reason']!='success',
            preparation_mode='online_inference' if online else 'offline_rollout',
            scope='Guarded simulator commissioning attempt; PPO from first decision; no guaranteed task success',
            spec=dict(control_strategy='ppo_only_trial',rear_model=str(policy),scene_config=str(scene),
                speed_cap_mps=speed_cap,require_zero_paint=False,live_map_region_veto=map_region_veto(c),
                live_speed_deadband_mps=live_speed_deadband(c)),
            target_id=target,initialization=initialization,model_identity=actor.identity,
            policy_input_count=actor.size,policy_training_timesteps=json.loads((policy/'metadata.json').read_text())['timesteps'],
            policy_label=c.get('direct_ppo',{}).get('runtime_policy_label','explicit_bundle'),
            execution_dynamics=dict(trained_speed_deadband_mps=c['vehicle'].get('speed_deadband_mps',0.),
                live_speed_deadband_mps=live_speed_deadband(c),
                changed_from_training=live_speed_deadband(c)!=c['vehicle'].get('speed_deadband_mps',0.)),
            scene_sha256=sha(scene),trajectory_sha256=sha(trajectory),snapshot_sha256=sha(snapshot),
            result=dict(reason='not_simulated',elapsed=0.,task_success_verified=False) if online else {k:info[k] for k in ['reason','elapsed','position_error','angle_error','gear_switches','line_crossings']},
            paint_acceptance='penalize_and_report')
        write_json(root/'report.json',report)
        if keep_actor:
            retained=True
            return report,actor
        return report
    finally:
        env.close()
        if not retained:actor.close()


class DirectTrialController(TrialController):
    def __init__(self,validation_report,trajectory,actor=None):
        report=json.loads(Path(validation_report).read_text());record=json.loads(Path(trajectory).read_text())
        self.spec=report['spec'];self.validation=report
        if report['status']!='ppo_only_experimental_replayed' or self.spec['control_strategy']!='ppo_only_trial':raise ValueError('Not an explicit PPO-only experimental trial')
        if report['trajectory_sha256']!=sha(trajectory) or report['scene_sha256']!=sha(self.spec['scene_config']):raise ValueError('PPO trial evidence changed')
        if record['config']!=load_config(self.spec['scene_config']) or record['initial']!=record['options']['state']:raise ValueError('PPO scene or initial state changed')
        target=record['config']['layout']['bays'][record['options']['bay_index']]['id']
        allowed=record['config'].get('direct_ppo',{}).get('target_ids')
        if allowed is not None and target not in allowed:raise ValueError('Target is not enabled in the policy catalog')
        if not record['steps'] or any(s.get('controller')!='ppo' for s in record['steps']):raise ValueError('Non-PPO action in direct trial')
        verify_snapshot(Path(self.spec['rear_model']).parent)
        self.c=record['config']['vehicle'];self.dt=record['config']['simulation']['dt']
        self.speed_cap=self.spec['speed_cap_mps']
        if self.dt!=.5 or not 0<self.speed_cap<=live_command_limit(record['config']):raise ValueError('PPO trial limits changed')
        self.map_region_veto=map_region_veto(record['config'])
        self.live_speed_deadband=live_speed_deadband(record['config'])
        if self.spec.get('live_speed_deadband_mps',record['config']['vehicle'].get('speed_deadband_mps',0.))!=self.live_speed_deadband:raise ValueError('Live speed deadband differs from frozen scene')
        if self.spec.get('live_map_region_veto',True)!=self.map_region_veto:raise ValueError('Map region veto differs from frozen scene')
        self.env=LiveParkingEnv(record['config']);self.env.reset(seed=record['seed'],options=record['options'])
        self.rear=actor if actor is not None else FrozenRear(self.spec['rear_model'],record['config'])
        if record['config'].get('direct_ppo',{}).get('required_observation_inputs') is not None and fingerprint(load_config(Path(self.spec['rear_model'])/'config.yaml'))!=fingerprint(record['config']):raise ValueError('Runtime PPO observation/action contract differs from trained policy')
        required=record['config'].get('direct_ppo',{}).get('required_observation_inputs')
        if required is not None and self.rear.size!=required:raise ValueError('Policy does not consume required boundary observations')
        trained_cap=self.env.sim.get('command_speed_cap_mps')
        if trained_cap is not None and self.speed_cap!=trained_cap:raise ValueError('Runtime command speed cap differs from training')
        if self.rear.identity!=report['model_identity']:raise ValueError('PPO checkpoint changed')
        self.initial=record['initial'];self.origin=np.asarray(self.env.config['layout']['world_origin'])
        self.world_yaw=self.env.config['layout']['world_yaw']
        # Deliberately no reference path: cached rollout is visualization/evidence only.
        self.switched=True;self.hold=0.;self.last_decision=None;self.action=encode(record['config'],[0.,0.])
        self.last_measurement_stamp=None
        self.line_crossings=0;self.line_active=False;self.phase='initializing'
        self.gate=None;self.reference=None;self.setup_decisions=0;self.ppo_decisions=0

    def observe(self,state,telemetry,obstacles,now,receipt_ages):
        info=super().observe(state,telemetry,obstacles,now,receipt_ages)
        stamp=state['header']['stamp'];stamp=stamp['sec']+stamp['nanosec']/1e9
        if self.last_measurement_stamp is not None:
            elapsed=stamp-self.last_measurement_stamp
            if elapsed<0:raise ValueError('NONMONOTONIC_MEASURED_STATE')
            self.env.elapsed+=elapsed
            self.env.observed_stopped_time=(self.env.observed_stopped_time+elapsed
                if abs(self.env.state.speed)<=self.c['gear_stop_speed'] and elapsed<=.3 else 0.)
        self.last_measurement_stamp=stamp
        if not self.env.parking_geometry():self.hold=0.
        return info

    def command(self):
        normalized,steer,requested_speed=self.env.command_targets(self.action)
        requested_speed=float(np.clip(requested_speed,-self.speed_cap,self.speed_cap))
        speed=0. if abs(requested_speed)<self.live_speed_deadband else requested_speed
        return dict(steer=steer,speed=speed,reason=self.phase,
            raw_policy_action=np.asarray(self.action).tolist(),normalized_action=normalized.tolist(),
            policy_target_speed_mps=requested_speed,deadband_applied=speed!=requested_speed,
            trained_speed_deadband_mps=self.c.get('speed_deadband_mps',0.),runtime_speed_deadband_mps=self.live_speed_deadband,
            policy_speed_cap_mps=self.env.command_speed_cap())

    def defer_prepared_motion(self,now,command,output):
        """Do not replace an action that gear/steering preparation has held.

        Continue observing real state and running collision/communication guards.
        A policy-selected stop still receives normal periodic decisions.
        """
        preparing=output['reason'] in ('BRAKE_BEFORE_SHIFT','WAIT_GEAR_ACK',
            'GEAR_SETTLING','WAIT_LAUNCH_STEERING')
        deferred=(self.last_decision is not None and preparing and output['stop']
                  and abs(command['speed'])>self.live_speed_deadband)
        if deferred:self.last_decision=now
        return deferred

    def decision(self,now):
        # P is observed as zero. Let the actor choose a direction from that
        # measured input; GearGuard keeps braking until the requested gear ACK.
        if self.env.state.gear not in (-1,0,1):raise ValueError('UNKNOWN_GEAR')
        if self.last_decision is not None and now-self.last_decision<self.dt-1e-6:return self.command()
        if self.last_decision is not None and now-self.last_decision>self.dt+.3:raise ValueError('POLICY_DECISION_DEADLINE_MISSED')
        obs=self.env.observation()
        if not np.isfinite(obs).all() or obs[25]<=.5:raise ValueError('INVALID_PPO_OBSERVATION')
        initially_parked=self.ppo_decisions==0 and self.env.parking_geometry()
        if initially_parked or self.env.success_geometry():
            self.hold+=self.dt;self.last_decision=now
            self.phase=('already_parked' if initially_parked else 'success') if self.hold>=self.env.sim['success_hold'] else 'parking_success_hold'
            self.action=encode(self.env.config,[self.env.state.steer/self.c['max_steer'],0.])
            return self.command()
        self.action=self.rear.predict(obs);self.ppo_decisions+=1
        if not np.isfinite(self.action).all():raise ValueError('INVALID_POLICY_ACTION')
        self.phase='ppo_select_gear' if self.env.state.gear==0 else 'ppo_parking';self.last_decision=now
        self.hold=self.hold+self.dt if self.env.success_geometry() else 0.
        if self.hold>=self.env.sim['success_hold']:
            self.phase='success';self.action=encode(self.env.config,[self.env.state.steer/self.c['max_steer'],0.])
        result=self.command()
        self.env.last_action=np.array([result['steer']/self.c['max_steer'],result['policy_target_speed_mps']/self.c['max_speed']],np.float32)
        return result

    def map_braking_clear(self,target_speed,target_steer,sensor_age):
        """Veto only. Never replace a PPO action with a planned driving action."""
        s=self.env.state;v=max(abs(s.speed),abs(target_speed))
        distance=v*(.6+sensor_age)+v*v/(2*.5)+.1
        direction=-1 if s.speed<-.025 or target_speed<-.01 else 1
        travel=np.linspace(0.,distance,max(2,math.ceil(distance/.02)+1))*direction
        bodies=[]
        for angle in (s.steer,target_steer):
            k=math.tan(angle)/self.c['wheelbase']
            xy=np.column_stack([travel,np.zeros(len(travel))]) if abs(k)<1e-9 else np.column_stack([np.sin(k*travel)/k,(1-np.cos(k*travel))/k])
            xy=xy@rotation(s.yaw).T+[s.x,s.y]
            bodies.extend(footprint(State(float(p[0]),float(p[1]),wrap(s.yaw+k*d)),self.c) for p,d in zip(xy,travel))
        bodies=np.asarray(bodies);x0,x1,y0,y1=self.env.sim['bounds']
        if np.any(bodies[:,:,0]<x0) or np.any(bodies[:,:,0]>x1) or np.any(bodies[:,:,1]<y0) or np.any(bodies[:,:,1]>y1):raise ValueError('PPO_BRAKING_SWEEP_OUTSIDE_MAP')
        padding=self.env.sim.get('live_braking_map_padding_m',.1)
        if not math.isfinite(padding) or not 0<=padding<=.5:raise ValueError('Invalid braking map padding')
        if self.map_region_veto and self.env.drivable is not None:
            hits=sorted({key for body in bodies for key in self.env.drivable.forbidden_hits(body,padding)})
            if hits:raise ValueError('PPO_OTHER_BAY_IN_BRAKING_SWEEP:'+','.join(hits))
        if self.map_region_veto and self.env.drivable is not None and not self.env.drivable.covers_many(bodies,padding).all():raise ValueError('PPO_BRAKING_SWEEP_OUTSIDE_MAP')
        return dict(clear=True,distance_m=distance,map_region_veto_enabled=self.map_region_veto)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['config','bundle','snapshot','target','output']:p.add_argument('--'+name,required=True)
    p.add_argument('--online',action='store_true',help='Check frozen policy inference without a full offline drive; live guards still apply')
    a=p.parse_args();print(json.dumps(prepare(a.config,a.bundle,a.snapshot,a.target,a.output,online=a.online),indent=2))


if __name__=='__main__':main()
