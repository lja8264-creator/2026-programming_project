"""Real-state policy commissioning, without sockets or vehicle-command publishers.

Only the frozen rear policy is supported. Map rays are explicitly static-map
diagnostics, never a claim that the live scene is obstacle free.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import yaml
from .env import ParkingEnv, load_config
from .learning import load_policy, fixed_cases, write_json
from .model import State
from .morai import GuardInput, RuntimeGuard
from .geometry import rotation,wrap


class ShadowPolicy:
    def __init__(self, bundle, case, contract):
        self.bundle=Path(bundle);self.config=load_config(self.bundle/'config.yaml')
        from .morai_commission import verify_snapshot
        verify_snapshot(self.bundle.parent)
        self.contract=contract
        if not math.isclose(contract['period_s'],self.config['simulation']['dt'],abs_tol=1e-9):
            raise ValueError('Policy decision period differs from training')
        if contract['raw_front_steer_sign'] not in (-1,1):raise ValueError('Explicit steering sign required')
        layout=self.config['layout']
        if layout.get('world_frame')!=contract['frame']:raise ValueError('Map world frame differs')
        self.origin=np.asarray(layout['world_origin'],float);self.world_yaw=float(layout['world_yaw'])
        if self.origin.shape!=(2,) or not np.isfinite(self.origin).all() or not math.isfinite(self.world_yaw):
            raise ValueError('Explicit finite world-to-training transform required')
        self.env=ParkingEnv(self.config)
        self.env.reset(seed=case['seed'],options=case['options']|dict(stage=3))
        self.model,self.norm=load_policy(self.bundle,self.config)
        if self.env.observation_space.shape!=(45,):raise ValueError('Rear commissioning requires the 45-input policy')
        self.guard=RuntimeGuard(stale_s=contract['stale_s'],gear_timeout_s=contract['gear_timeout_s'])

    def inspect(self, state, telemetry, now, state_receipt_age=0., telemetry_receipt_age=0.):
        blockers=['SHADOW_ONLY','POSE_REFERENCE_NOT_CERTIFIED','MAP_ALIGNMENT_NOT_CERTIFIED','LIVE_SPACE_NOT_VALIDATED']
        result=dict(command_transmission=False,target_id=self.env.bay['id'],actuation_blockers=blockers,
                    input_blockers=[],policy_action=None,guarded_command=dict(stop=True,speed_mps=0.),
                    obstacle_source='CONFIGURED_STATIC_MAP_NOT_LIVE_SENSING')
        problems=result['input_blockers']
        if state is None:problems.append('WAIT_STATE')
        if telemetry is None:problems.append('WAIT_TELEMETRY')
        if problems:return result
        try:
            stamp=state['header']['stamp'];stamp=stamp['sec']+stamp['nanosec']/1e9
            age=now-stamp;tel_age=now-float(telemetry['stamp_sec'])
            result['state_age_s']=age;result['telemetry_age_s']=tel_age
            if not all(math.isfinite(v) and 0<=v<=self.contract['stale_s'] for v in
                       [age,tel_age,state_receipt_age,telemetry_receipt_age]):problems.append('STALE_OR_FUTURE_INPUT')
            if abs(stamp-telemetry['stamp_sec'])>self.contract['max_stamp_skew_s']:problems.append('UNSYNCHRONIZED_INPUT')
            if state['status']!=1:problems.append('INVALID_STATE')
            if state['header']['frame_id']!=self.contract['frame'] or telemetry['frame_id']!=self.contract['frame']:problems.append('FRAME_MISMATCH')
            if state['map_id']!=self.contract['expected_map_id'] or telemetry['map_id']!=state['map_id']:problems.append('MAP_ID_MISMATCH')
            if telemetry['packet_length']!=245:problems.append('UNVERIFIED_PACKET_LAYOUT')
            p=state['pose']['position'];q=state['pose']['orientation'];speed=state['twist']['linear']['x']
            values=[p['x'],p['y'],q['x'],q['y'],q['z'],q['w'],speed,telemetry['front_steer_angle_deg_raw']]
            if not np.isfinite(values).all():raise ValueError('Nonfinite pose or feedback')
            qnorm=sum(q[k]**2 for k in ('x','y','z','w'))
            if not .99<=qnorm<=1.01:problems.append('INVALID_QUATERNION')
            yaw=math.atan2(2*(q['w']*q['z']+q['x']*q['y']),1-2*(q['y']**2+q['z']**2))
            steer=math.radians(telemetry['front_steer_angle_deg_raw'])*self.contract['raw_front_steer_sign']
            gear={4:1,2:-1}.get(telemetry['gear'])
            result['reported_pose']=[p['x'],p['y'],yaw]
            local_xy=(np.array([p['x'],p['y']])-self.origin)@rotation(self.world_yaw)
            local_yaw=wrap(yaw-self.world_yaw)
            result['training_pose']=[*local_xy.tolist(),local_yaw]
            result['world_to_training']=dict(origin=self.origin.tolist(),yaw_rad=self.world_yaw)
            rules=self.config['simulation']['aisle_start']
            distance=float(np.linalg.norm(local_xy-self.env.goal[:2]))
            heading_error=abs(wrap(local_yaw-self.env.goal[2]))
            result['rear_start_diagnostics']=dict(goal_distance_m=distance,heading_error_rad=heading_error,
                configured_start_distance_m=rules['goal_distance_m'],configured_heading_jitter_rad=rules['heading_jitter_rad'],
                note='Start-distribution check only; not a guarantee for states reached during parking')
            # This commissioning session has no validated front-approach adapter.
            # Refuse to initialize a rear-only policy from a front/side-facing pose.
            if heading_error>rules['heading_jitter_rad']+1e-6:problems.append('REAR_START_HEADING_OUTSIDE_VALIDATED_RANGE')
            lo,hi=rules['goal_distance_m']
            if not lo-1e-6<=distance<=hi+1e-6:problems.append('REAR_START_DISTANCE_OUTSIDE_VALIDATED_RANGE')
            result['wire_gear']=telemetry['gear']
            if gear is None:problems.append('WAIT_DRIVE_OR_REVERSE_FEEDBACK')
            if abs(speed)>self.env.c['max_speed']+.1:problems.append('SPEED_OUTSIDE_POLICY_RANGE')
            if abs(steer)>self.env.c['max_steer']+.01:problems.append('STEERING_OUTSIDE_POLICY_RANGE')
            for field,key in [('length_m',None),('width_m','width'),('wheelbase_m','wheelbase')]:
                expected=self.env.c[key] if key else self.env.c['front']+self.env.c['rear']
                measured=float(telemetry[field])
                if not math.isfinite(measured) or abs(measured-expected)>.03:problems.append('VEHICLE_DIMENSION_MISMATCH');break
            x0,x1,y0,y1=self.env.sim['bounds']
            result['configured_bounds']=[x0,x1,y0,y1]
            if not (x0<=local_xy[0]<=x1 and y0<=local_xy[1]<=y1):problems.append('OUTSIDE_CONFIGURED_MAP')
            local=(self.env.goal[:2]-local_xy)@rotation(local_yaw)
            result['goal_in_reported_vehicle_frame_m']=local.tolist()
            if np.any(np.abs(local)>12):problems.append('TARGET_OUTSIDE_OBSERVATION_RANGE')
            if problems:return result
            # Do not integrate or overwrite measured velocity with the command.
            self.env.state=State(*local_xy,local_yaw,speed,steer,gear)
            if self.env._collision() or self.env._outside():
                problems.append('STATIC_MAP_BODY_COLLISION_OR_BOUNDARY');return result
            self.env.estimate=self.env.provider.read(self.env)
            raw=self.env.observation()
            action=self.model.predict(self.norm.normalize_obs(raw.copy()) if self.norm else raw,deterministic=True)[0]
            result['observation']=raw.tolist();result['policy_action']=action.tolist()
            result['policy_target']=dict(steering_rad=float(action[0]*self.env.c['max_steer']),speed_mps=float(action[1]*self.env.c['max_speed']))
            # An unverified static obstacle map is insufficient to authorize driving.
            sample=GuardInput(stamp,True,speed,steer,gear,True,0.,False)
            result['guarded_command']=self.guard.apply(sample,**dict(target_steer=result['policy_target']['steering_rad'],target_speed=result['policy_target']['speed_mps'],now=now))
        except (KeyError,TypeError,ValueError,OverflowError) as exc:
            problems.append('MALFORMED_INPUT');result['input_error']=str(exc)
        return result

    def close(self):
        self.env.close()
        if self.norm is not None:self.norm.close()


def run(bundle,cases,contract,output,seconds=15.,target='angled_10'):
    if not math.isfinite(seconds) or seconds<=0:raise ValueError('Positive duration required')
    root=Path(output)
    if root.exists():raise ValueError('Preserve evidence: use a new output folder')
    config=load_config(Path(bundle)/'config.yaml');index=next(i for i,b in enumerate(config['layout']['bays']) if b['id']==target)
    case=next(c for c in fixed_cases(cases) if c['options']['bay_index']==index)
    shadow=ShadowPolicy(bundle,case,yaml.safe_load(Path(contract).read_text()))
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    from rosidl_runtime_py.convert import message_to_ordereddict
    from vehicle_state_interface_msgs.msg import CmdAndPoseVel
    from std_msgs.msg import String
    root.mkdir(parents=True);stream=(root/'observations.jsonl').open('w');rclpy.init();node=Node('parking_policy_shadow')
    latest=dict(state=None,telemetry=None,state_rx=0.,telemetry_rx=0.);counts=Counter();inferences=0;last=None
    initial_count=shadow.norm.obs_rms.count if shadow.norm else None
    def state_cb(msg):latest.update(state=message_to_ordereddict(msg),state_rx=time.monotonic())
    def telemetry_cb(msg):
        try:latest.update(telemetry=json.loads(msg.data),telemetry_rx=time.monotonic())
        except ValueError:latest.update(telemetry=None)
    qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(CmdAndPoseVel,shadow.contract['state_topic'],state_cb,qos)
    node.create_subscription(String,shadow.contract['telemetry_topic'],telemetry_cb,qos)
    start=time.monotonic();next_tick=start
    try:
        while rclpy.ok() and time.monotonic()-start<seconds:
            rclpy.spin_once(node,timeout_sec=.01);mono=time.monotonic()
            if mono<next_tick:continue
            next_tick=mono+shadow.contract['period_s'];now=node.get_clock().now().nanoseconds/1e9
            last=shadow.inspect(latest['state'],latest['telemetry'],now,mono-latest['state_rx'],mono-latest['telemetry_rx'])
            stream.write(json.dumps(dict(host_ros_s=now,**last),allow_nan=False)+'\n');stream.flush()
            # Atomic status lets the operator inspect a running, read-only session.
            pending=root/'latest.json.tmp';pending.write_text(json.dumps(dict(host_ros_s=now,**last),allow_nan=False,indent=2))
            pending.replace(root/'latest.json')
            counts.update(last['input_blockers']);inferences+=last['policy_action'] is not None
    finally:
        unchanged=shadow.norm is None or shadow.norm.obs_rms.count==initial_count
        write_json(root/'summary.json',dict(command_transmission=False,ros_domain_id=os.environ.get('ROS_DOMAIN_ID','0'),
            policy=str(Path(bundle).resolve()),target=target,inferences=inferences,input_blocker_counts=dict(counts),
            normalization_unchanged=unchanged,elapsed_s=time.monotonic()-start,last_sample=last))
        stream.close();shadow.close();node.destroy_node();rclpy.shutdown()
    print((root/'summary.json').read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('bundle','cases','contract','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--seconds',type=float,default=15.);p.add_argument('--target',default='angled_10');a=p.parse_args()
    run(a.bundle,a.cases,a.contract,a.output,a.seconds,a.target)


if __name__=='__main__':main()
