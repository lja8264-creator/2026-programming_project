"""Separate camera trial processes; no normal navigation topics are published."""
import argparse
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data,QoSProfile,ReliabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as PathMsg
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import CmdAndPoseVel

# These existing, read-only helpers are reused; the production modules/settings
# are never edited or instantiated as command senders by this experiment.
from morai_vehicle_interface.vehicle_command_bridge import control_packet
from morai_vehicle_interface.longitudinal_control import SpeedPID
from core import Settings, Slew, center_path, pursuit, camera_pose, fresh,steering_rate,same_lane_profile,speed_limits
from stability import MotionHistory,LaneStabilizer,CurvatureHistory,rebase,forward_only




def seconds(stamp):return stamp.sec+stamp.nanosec/1e9


class Inputs(Node):
    def __init__(self,name,args):
        super().__init__(name)
        self.args=args;self.cfg=Settings(speed_kmh=args.speed_kmh,camera_id=getattr(args,'camera_id',1));self.cfg.validate()
        self.prefix=f'/camera{self.cfg.camera_id}_test'
        self.window=f'Camera {self.cfg.camera_id} center follow TEST - S start / SPACE stop / Q quit'
        self.lane=None;self.state=None;self.lane_rx=self.state_rx=0.
        self.pose=None;self.sensor_file=None
        self.last_pair=None
        self.motion=MotionHistory();self.lane_filter=LaneStabilizer();self.pose_fault=None;self.motion_audit={}
        self.curvature_history=CurvatureHistory()
        latest=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        topic='/camera5/lane_detection'if self.cfg.camera_id==5 else '/perception/lane_detection'
        self.create_subscription(String,topic,self.on_lane,latest)
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_state,latest)

    def on_lane(self,msg):
        try:
            data=json.loads(msg.data)
            if not isinstance(data,dict):raise ValueError('INVALID_LANE_MESSAGE')
            self.lane=data
        except (TypeError,ValueError):self.lane=None
        self.lane_rx=time.monotonic()

    def on_state(self,msg):
        if self.state is not None and seconds(msg.header.stamp)<seconds(self.state.header.stamp):return
        self.state=msg;self.state_rx=time.monotonic();self.pose_fault=None
        if msg.status!=CmdAndPoseVel.VALID:return
        p,q=msg.pose.position,msg.pose.orientation
        values=[p.x,p.y,q.x,q.y,q.z,q.w,msg.twist.linear.x]
        if (not np.isfinite(values).all()or not .99<=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w<=1.01
                or not msg.header.frame_id):self.pose_fault='INVALID_VEHICLE_POSE';return
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        self.motion.add(seconds(msg.header.stamp),[p.x,p.y,yaw],msg.twist.linear.x,msg.map_id,msg.header.frame_id)

    def assessment(self):
        now=self.get_clock().now().nanoseconds/1e9;mono=time.monotonic()
        speed=0.
        state_ready=False
        try:
            if self.state is None or self.state.status!=CmdAndPoseVel.VALID:raise ValueError('WAIT_VEHICLE_STATE')
            if mono-self.state_rx>.3:raise ValueError('VEHICLE_RECEIPT_STALE')
            fresh(seconds(self.state.header.stamp),now,.3,'VEHICLE')
            if (self.state.child_frame_id!='base_link' or self.state.status_packet_length not in (181,245)
                    or self.state.map_id<0):raise ValueError('VEHICLE_LAYOUT_OR_FRAME')
            speed=float(self.state.twist.linear.x)
            if self.pose_fault:raise ValueError(self.pose_fault)
            state_ready=True
        except ValueError:
            if self.args.drive:raise
        if self.lane is None or mono-self.lane_rx>self.cfg.lane_timeout_s:raise ValueError(f'WAIT_CAMERA_{self.cfg.camera_id}_CENTER')
        data=self.lane;detection=data.get('status')
        if detection!='detected':
            previous=self.last_pair
            # A single-boundary dropout does not erase the previous real pair.
            # Reuse ONLY its remaining observed support and ORIGINAL deadline,
            # with measured ego-motion coverage; never consume estimated lines.
            same=previous is not None and same_lane_profile(previous,data)
            if detection not in ('estimated','held')or not same:raise ValueError('LANE_PAIR_NOT_DETECTED')
            data=previous
        if self.args.drive and self.cfg.speed_kmh>40 and data.get('bev',{}).get('far_m',0)<10:
            raise ValueError('NEED_FAR_LANE_PROFILE')
        sensor=data['bev']['sensor_file']
        if sensor!=self.sensor_file:
            self.pose=camera_pose(sensor,self.cfg.camera_id);self.sensor_file=sensor
        path=center_path(data,self.pose,now,self.cfg)
        capture_age=now-path['stamp']
        if state_ready:
            try:
                before=self.motion.at(path['stamp'])
                # Vehicle freshness has already been checked against 0.3s.
                # Match that bound for current-pose prediction; the old 0.15s
                # limit stopped otherwise valid 0.17s-delayed simulator input.
                current=self.motion.at(now,max_extrapolation_s=.3)
            except ValueError as error:
                samples=self.motion.samples
                self.motion_audit=dict(error=str(error),capture_stamp_s=path['stamp'],now_s=now,
                    earliest_pose_s=samples[0][0]if samples else None,
                    latest_pose_s=samples[-1][0]if samples else None,
                    maximum_pose_gap_s=max((samples[i][0]-samples[i-1][0]for i in range(1,len(samples))),default=0.))
                raise
            path=forward_only(dict(path,xy=rebase(path['xy'],before,current)))
            key=(self.motion.key,self.motion.generation,sensor,
                data['bev']['near_m'],data['bev']['far_m'],data['bev']['width_m'])
            path=self.lane_filter.update(path,current,key)
            fresh(path['stamp'],now,self.cfg.lane_timeout_s,'ACCEPTED_CAMERA')
            self.motion_audit=dict(capture_age_s=capture_age,
                pose_prediction_age_s=max(0.,now-self.motion.samples[-1][0]),
                compensated_translation_m=float(np.linalg.norm(current[:2]-before[:2])),
                compensated_yaw_rad=float(current[2]-before[2]),filter=self.lane_filter.audit,
                observed_far_m=float(path['xy'][-1,0]))
        else:self.motion_audit=dict(mode='PREVIEW_NO_EGO_STATE',capture_age_s=capture_age)
        self.motion_audit['current_detection']=detection
        self.motion_audit['previous_pair_used']=data is not self.lane
        self.motion_audit['camera_synchronization']=data.get('synchronization',{})
        self.motion_audit['ground_plane']=data.get('bev',{}).get('ground_plane')
        self.last_pair=data
        desired=pursuit(path,speed,self.cfg)
        key=(self.motion.key,self.motion.generation,sensor,
            data['bev']['near_m'],data['bev']['far_m'],data['bev']['width_m'])
        limiting=self.curvature_history.update(path['stamp'],desired['limiting_curvature'],desired['curvature'],key)
        desired=speed_limits(desired,self.cfg,limiting)
        desired['curvature_filter']=dict(self.curvature_history.audit)
        return path,desired

    def competing_command_owner(self):
        return (self.count_publishers('/vehicle/control_cmd')>0
                or self.count_publishers('/tunnel_test/control_cmd')>0)


class Controller(Inputs):
    def __init__(self,args):
        super().__init__(f'camera{getattr(args,"camera_id",1)}_center_test_controller',args)
        self.command=self.create_publisher(String,self.prefix+'/control_cmd',1)
        self.status=self.create_publisher(String,self.prefix+'/status',10)
        self.path_pub=self.create_publisher(PathMsg,self.prefix+'/local_path',1)
        self.target_pub=self.create_publisher(PoseStamped,self.prefix+'/lookahead',1)
        self.create_subscription(String,self.prefix+'/actuator_status',self.on_actuator,qos_profile_sensor_data)
        self.create_service(Trigger,self.prefix+'/start',self.start_service)
        self.create_service(Trigger,self.prefix+'/stop',self.stop_service)
        self.active=False;self.reason='PREVIEW' if not args.drive else 'DISARMED'
        self.actuator={};self.actuator_rx=0.;self.stable=0;self.last_lane_stamp=None
        self.last_tick=time.monotonic();self.slew=Slew();self.started=0.;self.distance=0.
        self.active_map=None;self.last_lateral=None
        self.log=Path(args.log_dir)/'controller.jsonl';self.log.parent.mkdir(parents=True,exist_ok=True)
        self.stream=self.log.open('a',buffering=1)
        if not args.no_window:
            cv2.namedWindow(self.window,cv2.WINDOW_NORMAL);cv2.resizeWindow(self.window,900,580)
        self.create_timer(.05,self.tick)

    def on_actuator(self,msg):
        try:self.actuator=json.loads(msg.data);self.actuator_rx=time.monotonic()
        except ValueError:self.actuator={}

    def start(self):
        if not self.args.drive:return False,'PREVIEW: run with --drive to enable simulator output'
        try:
            self.assessment()
            if self.stable<5:raise ValueError('NEED_5_DISTINCT_LANE_FRAMES')
            if abs(self.state.twist.linear.x)>.1:raise ValueError('START_REQUIRES_STOPPED_VEHICLE')
            if self.competing_command_owner():raise ValueError('OTHER_CONTROLLER_PRESENT')
            if time.monotonic()-self.actuator_rx>.3 or not self.actuator.get('ready'):
                raise ValueError('ACTUATOR_NOT_READY')
        except (ValueError,TypeError,KeyError,AttributeError,OSError)as e:return False,str(e)
        self.active=True;self.reason='TRACK';self.started=time.monotonic();self.distance=0.
        self.active_map=self.state.map_id;self.last_lateral=None;self.slew.reset()
        return True,f'Camera-{self.cfg.camera_id} center following started'

    def start_service(self,req,response):
        response.success,response.message=self.start();return response

    def stop(self,reason):self.active=False;self.reason=reason;self.slew.reset()

    def stop_service(self,req,response):
        self.stop('MANUAL_STOP');response.success=True;response.message='Stopped';return response

    def publish_geometry(self,path,desired):
        msg=PathMsg();msg.header.frame_id='base_link'
        # Points have been rebased into the CURRENT ego frame. Source camera
        # time stays separately in control/status instead of misdating this TF.
        msg.header.stamp=self.get_clock().now().to_msg()
        for x,y in path['xy']:
            p=PoseStamped();p.header=msg.header;p.pose.position.x=float(x);p.pose.position.y=float(y);p.pose.orientation.w=1.
            msg.poses.append(p)
        self.path_pub.publish(msg)
        target=PoseStamped();target.header=msg.header
        target.pose.position.x=desired['target_xy'][0];target.pose.position.y=desired['target_xy'][1]
        target.pose.orientation.w=1.;self.target_pub.publish(target)

    def tick(self):
        mono=time.monotonic();dt=min(.1,max(0.,mono-self.last_tick));self.last_tick=mono
        path=None;desired=None;fault=None
        try:
            path,desired=self.assessment();self.publish_geometry(path,desired)
            if self.last_lane_stamp is not None and path['stamp']<self.last_lane_stamp:
                raise ValueError('CAMERA_TIME_REVERSED')
            if path['stamp']!=self.last_lane_stamp:self.stable+=1;self.last_lane_stamp=path['stamp']
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,OSError)as e:
            fault=str(e);self.stable=0
            empty=PathMsg();empty.header.frame_id='base_link';empty.header.stamp=self.get_clock().now().to_msg()
            self.path_pub.publish(empty)
        if self.active:
            if fault:self.stop(fault)
            elif self.competing_command_owner():self.stop('OTHER_CONTROLLER_PRESENT')
            elif self.state.map_id!=self.active_map:self.stop('SIM_SCENE_CHANGED')
            elif mono-self.actuator_rx>.3 or not self.actuator.get('ready'):self.stop('ACTUATOR_STOP')
            elif mono-self.started>=self.args.duration_s or self.distance>=self.args.distance_m:self.stop('TEST_FINISHED')
            elif self.last_lateral is not None and abs(desired['lateral_m']-self.last_lateral)>.7:self.stop('CENTER_LINE_JUMP')
            else:
                self.slew.update(desired,dt,self.cfg,self.state.twist.linear.x)
                self.distance+=max(0.,self.state.twist.linear.x)*dt
                self.last_lateral=desired['lateral_m']
        command=dict(stamp_s=self.get_clock().now().nanoseconds/1e9,
            lane_stamp_s=path['stamp']if path is not None else None,
            map_id=self.state.map_id if self.state is not None else -1,
            active=self.active,stop=not self.active,target_mps=self.slew.target if self.active else 0.,
            angle_rad=self.slew.angle if self.active else 0.)
        self.command.publish(String(data=json.dumps(command)))
        status=dict(command,mode='DRIVE'if self.args.drive else 'PREVIEW',reason=self.reason if not fault else fault,
            lane_ready=desired is not None,ready_frames=self.stable,
            actual_kmh=self.state.twist.linear.x*3.6 if self.state is not None else None,
            requested_kmh=self.cfg.speed_kmh,preview=desired,distance_m=self.distance,
            settings=asdict(self.cfg),global_route_used=False,motion_alignment=self.motion_audit,
            actuator=dict(self.actuator),actuator_receipt_age_s=mono-self.actuator_rx if self.actuator_rx else None)
        self.status.publish(String(data=json.dumps(status)));self.stream.write(json.dumps(status)+'\n')
        if not self.args.no_window:self.display(status,path,desired)

    def display(self,status,path,desired):
        canvas=np.full((580,900,3),25,np.uint8)
        extent=max(12.,float(path['xy'][-1,0])+1.)if path is not None else 12.
        scale=min(45.,480./extent)
        def pixel(x,y):return (int(690-y*scale),int(535-x*scale))
        cv2.line(canvas,pixel(0,-3),pixel(0,3),(160,160,160),1)
        cv2.rectangle(canvas,pixel(1, .8),pixel(-.5,-.8),(220,130,40),2)
        if path is not None:
            pts=np.array([pixel(x,y)for x,y in path['xy']],np.int32)
            cv2.polylines(canvas,[pts],False,(0,230,0),3)
            cv2.circle(canvas,pixel(*desired['target_xy']),7,(0,220,255),-1)
        lines=[f'CAMERA {self.cfg.camera_id} CENTER FOLLOW - '+status['mode'],
            ('RUNNING'if self.active else 'STOPPED')+' | '+status['reason'],
            ('Actual unknown'if status['actual_kmh']is None else f"Actual {status['actual_kmh']:.1f} km/h"),
            f"Target {self.slew.target*3.6:.1f} / {self.cfg.speed_kmh:.0f} km/h",
            f"Steering {math.degrees(self.slew.angle):+.1f} deg",
            f"Ready frames {self.stable}; distance {self.distance:.1f} m",
            f'Green: Camera-{self.cfg.camera_id} center | Yellow: lookahead',
            'S start | SPACE stop | Q quit']
        for i,text in enumerate(lines):cv2.putText(canvas,text,(15,35+i*35),cv2.FONT_HERSHEY_SIMPLEX,.56,(230,230,230),1,cv2.LINE_AA)
        cv2.imshow(self.window,canvas);key=cv2.waitKey(1)&255
        if key==ord('s'):
            ok,message=self.start()
            if not ok:self.reason=message
        elif key==ord(' '):self.stop('MANUAL_STOP')
        elif key in (ord('q'),27)or cv2.getWindowProperty(self.window,cv2.WND_PROP_VISIBLE)<1:
            self.stop('CLOSED');self.context.try_shutdown()

    def destroy_node(self):
        self.stop('SHUTDOWN');self.stream.close()
        if not self.args.no_window:cv2.destroyWindow(self.window)
        return super().destroy_node()


class Actuator(Inputs):
    def __init__(self,args):
        if args.drive:
            # The runner hands over the SAME locked file description. A raw
            # app invocation must not bypass the normal stack's command lock.
            if args.lease_fd is None:raise ValueError('DRIVE_REQUIRES_TEST_RUNNER')
            lease=os.fstat(args.lease_fd)
            expected=(Path(__file__).resolve().parents[2]/'.navigation.lock').stat()
            if (lease.st_dev,lease.st_ino)!=(expected.st_dev,expected.st_ino):
                raise ValueError('INVALID_DRIVE_LEASE')
            fcntl.flock(args.lease_fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        super().__init__(f'camera{getattr(args,"camera_id",1)}_center_test_actuator',args)
        self.command=None;self.command_rx=0.;self.session=False;self.latched=False
        self.last_sent_angle=0.;self.last_actuation=time.monotonic()
        # Preview never even opens the command socket.
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)if args.drive else None
        self.pid=SpeedPID(max_accel=self.cfg.target_rise_mps2,max_decel=2.,acceleration_feedforward=True)
        self.fresh_steering=Slew()
        self.audit_stream=(Path(args.log_dir)/'actuator.jsonl').open('a',buffering=1)
        self.create_subscription(String,self.prefix+'/control_cmd',self.on_command,qos_profile_sensor_data)
        self.status=self.create_publisher(String,self.prefix+'/actuator_status',10)
        self.create_timer(.05,self.tick)

    def on_command(self,msg):
        try:
            value=json.loads(msg.data)
            if not isinstance(value,dict):raise ValueError()
            self.command=value
        except (ValueError,TypeError):self.command=None
        self.command_rx=time.monotonic()

    def send(self,speed=0.,angle=None,stop=True,acceleration=None):
        if angle is None:angle=self.last_sent_angle if stop else 0.
        if self.sock is not None and self.state is not None and self.state.status_packet_length in (181,245):
            self.sock.sendto(control_packet(speed,angle,stop,self.state.status_packet_length,
                hold_steering_on_stop=True,acceleration_mps2=acceleration),('127.0.0.1',9093))
            self.last_sent_angle=angle

    def tick(self):
        ready=False;permitted=False;reason='WAITING';c=self.command
        camera_superseded=False;accepted_camera_stamp=None
        mono=time.monotonic();dt=min(.1,max(0.,mono-self.last_actuation));self.last_actuation=mono
        try:
            path,desired=self.assessment()
            if self.args.drive and self.competing_command_owner():raise ValueError('OTHER_CONTROLLER_PRESENT')
            if c is None or time.monotonic()-self.command_rx>.15:raise ValueError('CONTROLLER_TIMEOUT')
            fresh(c['stamp_s'],self.get_clock().now().nanoseconds/1e9,.15,'COMMAND')
            if self.count_publishers(self.prefix+'/control_cmd')!=1:raise ValueError('COMMAND_OWNER')
            if type(c['active'])is not bool or type(c['stop'])is not bool:raise ValueError('INVALID_COMMAND')
            if c['map_id']!=(self.state.map_id if self.state is not None else -1):raise ValueError('COMMAND_MAP_MISMATCH')
            target=float(c['target_mps']);angle=float(c['angle_rad'])
            if (not np.isfinite([target,angle]).all() or not 0<=target<=self.cfg.speed_kmh/3.6+.05
                    or abs(angle)>math.radians(self.cfg.max_steer_deg)):raise ValueError('COMMAND_LIMIT')
            if c['active']and not c['stop']:
                if self.latched:raise ValueError('RESTART_REQUIRED')
                now=self.get_clock().now().nanoseconds/1e9
                # The controller's observation must have been valid when its
                # command was formed. Independently validated CURRENT camera
                # data still has the original 0.5s expiry in assessment().
                fresh(c['lane_stamp_s'],c['stamp_s'],self.cfg.lane_timeout_s,'COMMAND_CAMERA')
                fresh(path['stamp'],now,self.cfg.lane_timeout_s,'ACTUATOR_CAMERA')
                accepted_camera_stamp=path['stamp']
                if now-c['lane_stamp_s']>self.cfg.lane_timeout_s:
                    if path['stamp']<=c['lane_stamp_s']:raise ValueError('COMMAND_CAMERA_STALE')
                    # A new real observation can arrive between the two 20Hz
                    # timers. Follow that observation instead of latching on
                    # the older command's camera deadline. Never renew or use
                    # expired geometry, and preserve steering smoothing/rate.
                    self.fresh_steering.angle=self.last_sent_angle
                    self.fresh_steering.update(desired,dt,self.cfg,self.state.twist.linear.x)
                    angle=self.fresh_steering.angle;camera_superseded=True
                target=float(min(target,desired['target_mps']))
                limit=steering_rate(self.cfg,self.state.twist.linear.x)*dt
                angle=self.last_sent_angle+float(np.clip(angle-self.last_sent_angle,-limit,limit))
                acceleration=self.pid.update(target,max(0.,self.state.twist.linear.x),seconds(self.state.header.stamp))
                self.send(target,angle,False,acceleration);self.last_sent_angle=angle
                permitted=True;self.session=True;reason='TRACK'
            else:
                if self.state is None or abs(self.state.twist.linear.x)<.1:self.latched=False
                self.session=False;self.pid.reset();reason='DISARMED'
            ready=not self.latched
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,OSError)as e:reason=str(e)
        if not permitted:
            if self.session:self.latched=True
            self.send();self.pid.reset()
        status=dict(ready=ready,reason=reason,drive_enabled=self.args.drive,
            sending_motion=permitted and self.args.drive,latched=self.latched,pid=self.pid.diagnostics,
            stamp_s=self.get_clock().now().nanoseconds/1e9,
            accepted_camera_stamp_s=accepted_camera_stamp,command_camera_superseded=camera_superseded,
            command_lane_stamp_s=c.get('lane_stamp_s')if isinstance(c,dict)else None,
            command_receipt_age_s=mono-self.command_rx if self.command_rx else None)
        self.status.publish(String(data=json.dumps(status)))
        self.audit_stream.write(json.dumps(status)+'\n')

    def destroy_node(self):
        try:
            if self.sock is not None:
                for _ in range(3):self.send()
        finally:
            if self.sock is not None:self.sock.close()
            self.audit_stream.close()
        return super().destroy_node()


def arguments():
    p=argparse.ArgumentParser()
    p.add_argument('--role',choices=['controller','actuator'],required=True)
    p.add_argument('--camera-id',type=int,choices=[5],default=5)
    p.add_argument('--drive',action='store_true');p.add_argument('--no-window',action='store_true')
    p.add_argument('--speed-kmh',type=float,default=60.)
    p.add_argument('--duration-s',type=float,default=120.);p.add_argument('--distance-m',type=float,default=500.)
    p.add_argument('--log-dir',required=True)
    p.add_argument('--lease-fd',type=int)
    return p.parse_args()


def main():
    args=arguments();rclpy.init();node=None
    try:
        node=(Controller if args.role=='controller'else Actuator)(args);rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
