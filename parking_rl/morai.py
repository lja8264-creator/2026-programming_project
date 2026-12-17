"""Read-only ROS preview and testable control guards. Never opens a UDP socket.

2D acceptance and unresolved feedback contracts intentionally block actuation.
Do not use the forward-only road VehicleControl bridge for reverse parking.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
import numpy as np
import yaml


@dataclass
class GuardInput:
    stamp: float
    state_valid: bool
    speed: float
    actual_steer: float | None
    gear: int | None
    target_valid: bool
    target_age: float
    space_valid: bool
    collision: bool = False


class RuntimeGuard:
    def __init__(self,stale_s=.3,gear_timeout_s=1.5):
        self.stale=stale_s;self.timeout=gear_timeout_s
        self.pending=None;self.request_time=None;self.fault=None

    def apply(self, sample, target_steer, target_speed, now):
        result=dict(stop=True,speed_mps=0.,steering_rad=0.,gear=sample.gear,reason='INVALID_STATE')
        values=[sample.stamp,sample.speed,now,target_steer,target_speed,sample.target_age]
        if (not sample.state_valid or not np.isfinite(values).all() or
            not 0<=now-sample.stamp<=self.stale):return result
        if sample.actual_steer is None or not math.isfinite(sample.actual_steer):
            return result|dict(reason='WAIT_MEASURED_STEERING')
        result['steering_rad']=sample.actual_steer
        if sample.gear not in (-1,1):return result|dict(reason='WAIT_GEAR_FEEDBACK')
        if self.fault:return result|dict(reason=self.fault)
        if sample.collision:
            self.fault='COLLISION'
            return result|dict(reason=self.fault)
        if not sample.target_valid or sample.target_age<0 or sample.target_age>5:
            return result|dict(reason='STOP_AND_REOBSERVE')
        if not sample.space_valid:return result|dict(reason='WAIT_SPACE_OBSERVATION')
        desired=1 if target_speed>.01 else -1 if target_speed<-.01 else sample.gear
        if self.pending is not None:
            if sample.gear==self.pending:self.pending=None;self.request_time=None
            elif now-self.request_time>self.timeout:
                self.fault='GEAR_ACK_TIMEOUT';return result|dict(reason=self.fault)
            else:return result|dict(gear=self.pending,reason='WAIT_GEAR_ACK')
        if desired!=sample.gear:
            if abs(sample.speed)>.03:return result|dict(reason='BRAKE_BEFORE_SHIFT')
            self.pending=desired;self.request_time=now
            return result|dict(gear=desired,reason='WAIT_GEAR_ACK')
        return dict(stop=False,speed_mps=target_speed,steering_rad=target_steer,gear=desired,reason='READY')


def existing_slot_detection(slot,covariance,viewpoint,frame,desired_forward_yaw):
    """Convert existing detector geometry only with explicit calibrated covariance.

    A line's direction is pi-ambiguous: selected parking exit orientation must be
    supplied explicitly. Marking confidence is not a covariance or vacancy.
    """
    from .tracking import Detection
    from .geometry import wrap
    if covariance is None:raise ValueError('Need measured camera+pose covariance; confidence is insufficient')
    if slot.get('world_frame')!=frame or slot.get('alignment_source')!='SOURCE_TIME_VEHICLE_POSE':raise ValueError('FRAME_OR_SOURCE_ALIGNMENT')
    if not slot.get('extent_complete',False):raise ValueError('PARTIAL_GEOMETRY')
    if not (all(slot.get('observed_edges',[])) and len(slot.get('observed_edges',[]))==4 or slot.get('open_ends_verified')):
        raise ValueError('UNSEEN_BOUNDARY')
    if slot.get('observation_source')=='POSE_PAINT_RECHECK':raise ValueError('RECHECK_IS_NOT_NEW_MEASUREMENT')
    p=np.asarray(slot['world_corners'],float)
    if p.shape not in ((4,2),(4,3)) or not np.isfinite(p).all():raise ValueError('INVALID_WORLD_CORNERS')
    direction=p[1,:2]-p[0,:2];yaw=math.atan2(direction[1],direction[0])
    if abs(wrap(yaw-desired_forward_yaw))>math.pi/2:yaw=wrap(yaw+math.pi)
    mean=np.r_[p[:,:2].mean(0),yaw,slot['depth_estimate_m'],slot['width_estimate_m']]
    return Detection(mean,np.asarray(covariance,float),slot['input_stamp_sec'],np.asarray(viewpoint),source_id=str(slot['id']))


def preview(config, model_directory, contract_path):
    # Imports remain optional for standalone 2D use.
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    from vehicle_state_interface_msgs.msg import CmdAndPoseVel
    from .learning import load_policy
    contract=yaml.safe_load(Path(contract_path).read_text())
    model,norm=load_policy(model_directory,config)

    class Preview(Node):
        def __init__(self):
            super().__init__('parking_rl_preview');self.state=None;self.telemetry={};self.slots={}
            self.create_subscription(CmdAndPoseVel,contract['state_topic'],self.on_state,1)
            self.create_subscription(String,contract['telemetry_topic'],self.on_telemetry,1)
            self.create_subscription(String,contract['slots_topic'],self.on_slots,1)
            self.publisher=self.create_publisher(String,contract['preview_topic'],1)
            self.create_timer(contract['period_s'],self.tick)
            self.get_logger().info('Read-only preview: publishes status JSON, never vehicle commands')

        def on_state(self,msg):self.state=msg
        def on_telemetry(self,msg):
            try:self.telemetry=json.loads(msg.data)
            except (ValueError,TypeError):self.telemetry={}
        def on_slots(self,msg):
            try:self.slots=json.loads(msg.data)
            except (ValueError,TypeError):self.slots={}
        def tick(self):
            reasons=[]
            if not contract['two_d_acceptance_passed']:reasons.append('2D_ACCEPTANCE_NOT_PASSED')
            if not contract['feedback_extension_deployed']:reasons.append('STEERING_FEEDBACK_EXTENSION_NOT_DEPLOYED')
            for key in ('pose_reference','actual_steering_feedback_topic','slot_measurement_covariance'):
                if contract.get(key) is None:reasons.append('UNCONFIRMED_'+key.upper())
            if not contract['geometry_calibration_validated']:reasons.append('GEOMETRY_UNCALIBRATED')
            if not contract['steering_mapping_validated']:reasons.append('STEERING_MAPPING_UNVALIDATED')
            age=None
            if self.state is None:reasons.append('WAIT_STATE')
            else:
                age=self.get_clock().now().nanoseconds/1e9-(self.state.header.stamp.sec+self.state.header.stamp.nanosec/1e9)
                if self.state.status!=self.state.VALID or not 0<=age<=contract['stale_s']:reasons.append('INVALID_OR_STALE_STATE')
                if self.state.header.frame_id!=contract['frame']:reasons.append('FRAME_MISMATCH')
            # This command is a connection diagnostic, not a partly working driver.
            # No fabricated steering, target, occupancy, or successful gear ack.
            reasons.append('ACTIVE_ADAPTER_NOT_COMMISSIONED')
            self.publisher.publish(String(data=json.dumps(dict(stop=True,speed_mps=0.,
                        reasons=reasons,state_age=age,slot_count=len(self.slots.get('slots',[])),
                        measured_dimensions=self.telemetry,model_loaded=True),allow_nan=False)))
    rclpy.init();node=Preview()
    try:rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        if norm is not None:norm.close()
