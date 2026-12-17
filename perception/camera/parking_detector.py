"""Read-only ROS adapter for camera parking markings from parking_sensor_last."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from collections import deque
from queue import Queue,Empty,Full
from threading import Thread

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException,SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from nav_msgs.msg import Odometry

from .parking_core import load_cameras, GroundView, EvidenceTracker, marking_candidates,CAMERA_NAMES
from .parking_tracking import GroundMotionTracker
from .parking_selection import NearestSlotSelector,visual_slot_occupancy
from .parking_selection import polygon_overlap
from .parking_temporal import TemporalPaintEvidence
from .parking_pose_fusion import PoseTimeline,GroundAnchor,WorldPaintEvidence,WorldSlotTracker


def draw_polygon(image, points, observed, color):
    points = np.rint(points).astype(int)
    for i in range(4):
        a, b = points[i], points[(i+1)%4]
        if observed[i]:
            cv2.line(image, tuple(a), tuple(b), color, 2, cv2.LINE_AA)
        else:
            for t in np.arange(0., 1., .15):
                p = np.rint(a+(b-a)*t).astype(int)
                q = np.rint(a+(b-a)*min(t+.07,1.)).astype(int)
                cv2.line(image, tuple(p), tuple(q), color, 1, cv2.LINE_AA)


class ParkingDetector(Node):
    def __init__(self, sensor_file, display=True, output_dir=None,vehicle_weights=None,excluded_camera_ids=(5,),focus_camera=None,ground_plane=None,pose_fusion=False):
        super().__init__('parking_marking_detector')
        self.source_io=None;self.source_executor=None;self.source_thread=None
        self.source_events=Queue(maxsize=800)
        cv2.setNumThreads(1)
        self.sensor_file = str(Path(sensor_file).resolve())
        self.sensor_sha256 = hashlib.sha256(Path(sensor_file).read_bytes()).hexdigest()
        self.last_sensor_check=0.
        self.sensor_changed=False
        self.ground_plane=np.zeros(3) if ground_plane is None else np.asarray(ground_plane,float)
        self.pose_fusion=bool(pose_fusion);self.pose_history=PoseTimeline()
        self.pose_generation=None;self.ground_anchor=None;self.source_timings={}
        models = load_cameras(sensor_file)
        excluded={CAMERA_NAMES[i] for i in excluded_camera_ids if i in CAMERA_NAMES}
        models={name:model for name,model in models.items() if name not in excluded}
        self.bridge = CvBridge()
        self.object_detector=None
        if vehicle_weights:
            import torch
            torch.set_num_threads(1)
            from ultralytics import YOLO
            self.object_detector=YOLO(vehicle_weights)
        self.display = display
        self.output_dir = Path(output_dir) if output_dir else None
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        self.started = time.monotonic()
        self.last_report = self.last_snapshot = 0.
        self.window = 'Parking recognition - '+Path(sensor_file).stem
        self.focus_camera=focus_camera
        self.window_placed=False
        self.latest_ms = 0.
        self.next_camera=0
        self.selector = NearestSlotSelector()
        self.target_preview = self.selector.empty()
        self.mission_status={}
        self.streams = {}
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        for name in ('right','left','rear_mount','front','front_original'):
            if name not in models:
                continue
            stream = dict(model=models[name],ground=GroundView(models[name],self.ground_plane), tracker=EvidenceTracker(),
                motion=GroundMotionTracker(), motion_status='WAITING',
                accumulation=WorldPaintEvidence() if self.pose_fusion else TemporalPaintEvidence(),
                world_tracker=WorldSlotTracker(),pose_alignment='WAIT_SOURCE_POSE',
                pending=deque(maxlen=10),timing_wait_reason=None,
                latest=None, received=None, processed_stamp=None, slots=[], overlay=None, bev=None,
                base_overlay=None,
                frames=0, rejected=0, error=None, input_age=None, frame_id=None)
            self.streams[name] = stream
            stream['subscription'] = self.create_subscription(Image,
                f'/parking/camera/{name}/image_raw', lambda m,s=stream:self.receive(s,m), qos)
        self.publisher = self.create_publisher(String, '/parking/slots', 1)
        self.status_publisher = self.create_publisher(String, '/parking/recognition_status', 1)
        self.target_publisher = self.create_publisher(String, '/parking/target_preview', 1)
        self.image_publisher = self.create_publisher(Image, '/parking/recognition/image_raw', qos)
        self.create_subscription(String,'/parking/mission_status',self.on_mission,1)
        if self.pose_fusion:
            # Pose/timing reception must not queue behind CPU inference or Qt.
            # Only the processing thread mutates pose history and map state.
            self.source_io=Node('parking_source_io',context=self.context)
            self.source_io.create_subscription(Odometry,'/localization/source_kinematic_state',lambda m:self.queue_source('pose',m),100)
            self.source_io.create_subscription(String,'/parking/camera_timing',lambda m:self.queue_source('timing',m),100)
            self.source_executor=SingleThreadedExecutor(context=self.context)
            self.source_executor.add_node(self.source_io)
            self.source_thread=Thread(target=self.spin_source,name='parking-source-io',daemon=True)
            self.source_thread.start()
        if display:
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window,1290,760)
        # Yield to image callbacks between cameras instead of blocking them
        # behind four CPU detector calls. Each camera retains real input stamps.
        self.create_timer(.05,self.process)
        self.get_logger().info(f'Camera markings only; sensor={self.sensor_file}; no vehicle command publishers')

    def on_mission(self,msg):
        try:self.mission_status=json.loads(msg.data)
        except (ValueError,TypeError):self.mission_status={}

    def queue_source(self,kind,msg):
        try:self.source_events.put_nowait((kind,msg))
        except Full:
            try:self.source_events.get_nowait()
            except Empty:pass
            try:self.source_events.put_nowait((kind,msg))
            except Full:pass

    def spin_source(self):
        try:self.source_executor.spin()
        except ExternalShutdownException:pass

    def drain_source(self):
        while True:
            try:kind,msg=self.source_events.get_nowait()
            except Empty:break
            if kind=='pose':self.on_pose(msg)
            else:self.on_timing(msg)

    def destroy_node(self):
        if self.source_executor is not None:
            self.source_executor.shutdown(timeout_sec=1.)
            self.source_thread.join(timeout=2.)
            self.source_io.destroy_node()
            self.source_executor=None;self.source_io=None;self.source_thread=None
        return super().destroy_node()

    def on_pose(self,msg):
        p=msg.pose.pose.position;q=msg.pose.pose.orientation
        self.pose_history.add(msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,
            [p.x,p.y,p.z],[q.x,q.y,q.z,q.w],msg.header.frame_id,msg.twist.twist.linear.x)

    def on_timing(self,msg):
        try:
            timing=json.loads(msg.data);name=timing['camera'];stamp=int(timing['source_stamp_ns'])
            if name in self.streams and timing.get('stamp_basis')=='MORAI_PACKET_SOURCE_EPOCH_SEC_NSEC':
                self.source_timings.setdefault(name,deque(maxlen=40)).append(stamp)
        except (KeyError,ValueError,TypeError):pass

    def aligned_pose(self,name,msg):
        ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        if ns not in self.source_timings.get(name,()):raise ValueError('WAIT_NATIVE_IMAGE_TIMESTAMP')
        if self.pose_history.rows and self.get_clock().now().nanoseconds/1e9-self.pose_history.rows[-1].stamp>.3:
            raise ValueError('SOURCE_POSE_STALE')
        pose=self.pose_history.at(ns/1e9)
        if self.pose_generation!=pose.generation:
            self.pose_generation=pose.generation;self.ground_anchor=None
            for stream in self.streams.values():
                stream['accumulation'].reset();stream['world_tracker'].reset();stream['tracker'].reset()
                stream.update(slots=[],overlay=None,base_overlay=None,bev=None,processed_stamp=None)
        if self.ground_anchor is None:self.ground_anchor=GroundAnchor(pose,self.ground_plane)
        return pose

    def ready_image(self,name,stream,now):
        reason='WAIT_BRACKETED_SOURCE_POSE'
        for msg,received in reversed(stream['pending']):
            stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
            if stamp==stream['processed_stamp'] or now-stamp>.6:continue
            if stream['processed_stamp'] is not None and stamp<stream['processed_stamp']:continue
            try:return msg,received,self.aligned_pose(name,msg)
            except ValueError as error:reason=str(error)
        raise ValueError(reason)

    def receive(self, stream, msg):
        # One latest message per camera. Reception of duplicates cannot extend evidence freshness.
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec*1e-9
        old = stream['latest']
        if old is not None:
            previous = old.header.stamp.sec + old.header.stamp.nanosec*1e-9
            if stamp == previous:
                return
        received=time.monotonic()
        stream.update(latest=msg,received=received)
        stream['pending'].append((msg,received))

    def invalidate(self, stream, reason):
        stream['tracker'].reset()
        stream['motion'].reset()
        if not self.pose_fusion or reason not in ('STALE_CAMERA','WAITING_FOR_CAMERA'):
            stream['accumulation'].reset();stream['world_tracker'].reset()
        stream.update(slots=[],error=reason,overlay=None,base_overlay=None,bev=None,motion_status=reason)

    def process(self):
        begin = time.perf_counter()
        if self.pose_fusion:self.drain_source()
        now_mono = time.monotonic()
        now = self.get_clock().now().nanoseconds*1e-9
        if now_mono-self.last_sensor_check>=1.:
            self.last_sensor_check=now_mono
            try:
                self.sensor_changed|=hashlib.sha256(Path(self.sensor_file).read_bytes()).hexdigest()!=self.sensor_sha256
            except OSError:
                self.sensor_changed=True
        camera_names=list(self.streams)
        selected_name=camera_names[self.next_camera%len(camera_names)] if camera_names else None
        self.next_camera+=1
        for name,s in self.streams.items():
            if self.sensor_changed:
                self.invalidate(s,'SENSOR_PRESET_CHANGED_RESTART_RECOGNITION')
                continue
            msg = s['latest']
            if msg is None or now_mono-s['received'] > .6:
                self.invalidate(s,'WAITING_FOR_CAMERA' if msg is None else 'STALE_CAMERA')
                continue
            stamp = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
            s['input_age'] = now-stamp
            if now-stamp > .6 or stamp-now > .1:
                self.invalidate(s,'STALE_OR_FUTURE_STAMP')
                continue
            if name!=selected_name:
                continue
            pose=None
            if self.pose_fusion:
                try:
                    msg,_,pose=self.ready_image(name,s,now)
                    stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
                    s['input_age']=now-stamp;s['timing_wait_reason']=None
                except ValueError as error:
                    s['timing_wait_reason']=str(error)
                    fresh_pose=(self.pose_history.rows and not self.pose_history.error and
                        now-self.pose_history.rows[-1].stamp<=.3 and
                        self.pose_generation==self.pose_history.generation)
                    if s['processed_stamp'] is not None and now-s['processed_stamp']<=.6 and fresh_pose:
                        # Keep the OLD observation stamp, not the pending image
                        # stamp. This is bounded freshness, never a new detection.
                        s['input_age']=now-s['processed_stamp'];s['error']=None
                        s['pose_alignment']='ALIGNED_WAITING_NEXT_FRAME'
                    else:
                        reason=('WAIT_NEW_POSE_GENERATION_IMAGE' if self.pose_generation!=self.pose_history.generation else
                            'SOURCE_POSE_STALE' if self.pose_history.rows and not fresh_pose else str(error))
                        s.update(slots=[],error=reason,
                            pose_alignment=str(error),motion_status=str(error))
                    continue
            if s['processed_stamp'] == stamp:
                continue
            try:
                frame = self.bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')
                if self.pose_fusion:
                    try:
                        plane=self.ground_anchor.body_plane(pose)
                        if np.max(abs(plane-s['ground'].plane))>1e-5:s['ground']=GroundView(s['model'],plane)
                        s['pose_alignment']='SOURCE_TIME_POSE_ALIGNED'
                    except ValueError as error:
                        s.update(slots=[],error=str(error),base_overlay=frame,overlay=frame.copy(),bev=None,
                            pose_alignment=str(error),motion_status=str(error))
                        continue
                s['processed_stamp'] = stamp
                if self.pose_fusion:bev,mask,weak_paint,endpoint_visible=s['ground'].warp(frame,include_weak=True)
                else:bev,mask=s['ground'].warp(frame)
                boxes=[]
                if self.object_detector is not None:
                    prediction=self.object_detector.predict(frame,classes=[0,1,2,3,5,7],conf=.3,imgsz=416,device='cpu',verbose=False)[0]
                    boxes=prediction.boxes.xyxy.cpu().numpy().tolist()
                object_image=np.zeros(frame.shape[:2],np.uint8)
                for x1,y1,x2,y2 in boxes:cv2.rectangle(object_image,(int(x1),int(y1)),(int(x2),int(y2)),255,-1)
                blocked=cv2.remap(object_image,s['ground'].map_x,s['ground'].map_y,cv2.INTER_NEAREST)
                visible=s['ground'].valid.copy();visible[blocked>0]=0
                image_visible=s['ground'].image_visibility(visible)
                if self.pose_fusion:
                    motion=None;s['motion'].status='SOURCE_TIME_POSE_ALIGNED'
                    s['motion'].metrics=dict(pose_bracket_gap_sec=pose.bracket_gap)
                else:
                    motion=s['motion'].update(frame,mask,stamp,feature_mask=image_visible,
                        image_to_bev=s['ground'].image_to_bev)
                candidates=marking_candidates(mask,valid_mask=s['ground'].valid)
                if self.pose_fusion:candidates=[s['world_tracker'].strict_candidate(c) for c in candidates]
                accumulated=(s['accumulation'].update_world(mask,visible,blocked,stamp,s['ground'],pose,weak_paint,endpoint_visible)
                    if self.pose_fusion else s['accumulation'].update(mask,visible,blocked,stamp,motion))
                if accumulated is not None:
                    paint,coverage=accumulated
                    accumulated_candidates=(s['accumulation'].local_candidates(s['ground'],pose) if self.pose_fusion
                        else marking_candidates(paint,valid_mask=coverage))
                    for raw in accumulated_candidates:
                        fused=s['accumulation'].verify(raw,mask)
                        if self.pose_fusion:
                            if not fused.get('temporal_verified'):continue
                            fused=s['accumulation'].to_body_candidate(fused,s['ground'],pose,self.ground_anchor)
                        # A complete current-frame observation already has its
                        # own stricter current-image evidence. Avoid duplicates.
                        if any(c.get('extent_complete') and polygon_overlap(c['polygon_bev'],fused['polygon_bev'])>.55 for c in candidates):continue
                        candidates.append(fused)
                # The detector tracker also sees accumulated verified paint;
                # motion failure has already reset that bank above.
                if self.pose_fusion:
                    candidates+=s['world_tracker'].reobserved(stamp,s['ground'],pose,self.ground_anchor,
                        s['accumulation'],cv2.bitwise_or(mask,weak_paint),visible)
                    polygons=[]
                    for c in candidates:
                        body=s['ground'].to_ground(c['polygon_bev'])
                        z=np.column_stack((body,np.ones(len(body))))@s['ground'].plane
                        world=np.column_stack((body,z))@pose.rotation.T+pose.position
                        polygons.append(world[:,:2])
                    tracked=s['world_tracker'].update(candidates,stamp,polygons)
                else:
                    support=mask if accumulated is None else cv2.bitwise_or(mask,accumulated[0])
                    tracked=s['tracker'].update(candidates,stamp,now,motion=motion,mask=support)
                overlay = frame.copy(); slots = []
                for x1,y1,x2,y2 in boxes:
                    cv2.rectangle(overlay,(int(x1),int(y1)),(int(x2),int(y2)),(0,0,255),2)
                for c in tracked:
                    ground = s['ground'].to_ground(c['polygon_bev'])
                    pixels,valid = s['ground'].project(ground)
                    if not valid.all() or not np.isfinite(pixels).all():
                        continue
                    color = (255,220,0) if c['state']=='MARKING_CONFIRMED' else (0,165,255)
                    draw_polygon(overlay,pixels,c['observed_edges'],color)
                    draw_polygon(bev,c['polygon_bev'],c['observed_edges'],color)
                    kind = ('FUSED' if c.get('temporal_verified') else 'MARKING') if c['state']=='MARKING_CONFIRMED' else 'PARTIAL' if c['state']=='PARTIAL_MARKING' else 'CANDIDATE'
                    label = f"{name}:{c['id']} {kind}"
                    p = np.rint(pixels.mean(axis=0)).astype(int)
                    p = (int(np.clip(p[0]-40,0,frame.shape[1]-170)),int(np.clip(p[1],20,frame.shape[0]-5)))
                    cv2.putText(overlay,label,p,cv2.FONT_HERSHEY_SIMPLEX,.40,(0,0,0),3,cv2.LINE_AA)
                    cv2.putText(overlay,label,p,cv2.FONT_HERSHEY_SIMPLEX,.40,color,1,cv2.LINE_AA)
                    direction = ground[1]-ground[0]
                    slots.append(dict(id=f"{name}:{c['id']}",camera=name,input_stamp_sec=stamp,
                        state=c['state'],occupancy=(c['occupancy'] if c.get('evidence_source')=='TEMPORAL_OBSERVED_PAINT' else visual_slot_occupancy(pixels,boxes,frame.shape)) if self.object_detector is not None else 'UNKNOWN',
                        occupancy_source=(c.get('occupancy_source','CAMERA_OBJECT_DETECTOR') if self.object_detector is not None else 'UNAVAILABLE'),confidence=c['confidence'],
                        evidence_source=c.get('evidence_source','CURRENT_FRAME_PAINT'),
                        temporal_verified=c.get('temporal_verified',False),
                        open_ends_verified=c.get('open_ends_verified',False),
                        alignment_source='SOURCE_TIME_VEHICLE_POSE' if self.pose_fusion else 'VISION_FLOW',
                        world_corners=c.get('world_corners'),world_frame=pose.frame if pose else None,
                        pose_stamp_sec=pose.stamp if pose else None,
                        world_measurement_residual_m=c.get('world_measurement_residual_m'),
                        ground_plane_at_observation=s['ground'].plane.tolist(),
                        coverage_fraction=c.get('coverage_fraction'),
                        occupancy_fresh_coverage_fraction=c.get('occupancy_fresh_coverage_fraction'),
                        accumulated_frames=c.get('accumulated_frames',1),viewpoint_span_m=c.get('viewpoint_span_m',0.),
                        observations=c['observations'],painted_edges=int(c['painted_edges']),
                        observation_source=c['observation_source'],
                        geometry_smoothed=c['geometry_smoothed'],prediction_age_sec=c['prediction_age_sec'],
                        extent_complete=c.get('extent_complete',True),
                        observed_edges=c['observed_edges'],polygon_image_px=pixels.round(2).tolist(),
                        corners_ground_estimate_m=ground.round(3).tolist(),
                        center_ground_estimate_m=ground.mean(axis=0).round(3).tolist(),
                        yaw_ground_estimate_rad=float(np.arctan2(direction[1],direction[0])),
                        width_estimate_m=c['width_m'],
                        depth_estimate_m=c['depth_m'] if c.get('extent_complete',True) else None,
                        visible_depth_estimate_m=c['depth_m']))
                s.update(slots=slots,overlay=overlay,base_overlay=overlay.copy(),bev=bev,error=None,frames=s['frames']+1,
                         motion_status=s['motion'].status,
                         frame_id=msg.header.frame_id)
            except (ValueError,TypeError,cv2.error,CvBridgeError) as exc:
                s['rejected'] += 1
                self.invalidate(s,str(exc))
        self.latest_ms = (time.perf_counter()-begin)*1000
        slots = [c for s in self.streams.values() for c in s['slots']]
        self.target_preview = self.selector.update(slots,now)
        self.target_preview['stamp_sec'] = now
        self.target_publisher.publish(String(data=json.dumps(self.target_preview,allow_nan=False)))
        selected = self.target_preview['selected_preview']
        for name,s in self.streams.items():
            if s['base_overlay'] is not None:
                s['overlay'] = s['base_overlay'].copy()
            if selected and selected['camera']==name and s['overlay'] is not None:
                points = np.array(selected['polygon_image_px'])
                draw_polygon(s['overlay'],points,selected['observed_edges'],(230,80,255))
                p = np.rint(points.mean(axis=0)).astype(int)
                label = f"MARKING PREVIEW ~{selected['distance_estimate_m']:.1f}m"
                cv2.putText(s['overlay'],label,(max(0,int(p[0])-80),max(20,int(p[1])-15)),
                    cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),3,cv2.LINE_AA)
                cv2.putText(s['overlay'],label,(max(0,int(p[0])-80),max(20,int(p[1])-15)),
                    cv2.FONT_HERSHEY_SIMPLEX,.42,(230,80,255),1,cv2.LINE_AA)
        payload = dict(schema_version=2,stamp_sec=now,sensor_file=self.sensor_file,
            sensor_sha256=self.sensor_sha256,frame_id='sensor_config_vehicle_ground_estimate',
            axes='x forward, y left, z up; origin from sensor config; configured reference ground plane',
            ground_plane_reference=self.ground_plane.tolist(),ground_plane_source=('POSE_ATTITUDE_WITH_CONFIGURED_GROUND_HEIGHT' if self.pose_fusion else 'CONFIGURED_REFERENCE_NOT_LIVE_MEASUREMENT'),
            input_stamp_basis='MORAI_PACKET_SOURCE_EPOCH_SEC_NSEC' if self.pose_fusion else 'ROS_IMAGE_HEADER',
            pose_fusion_enabled=self.pose_fusion,source_pose_samples=len(self.pose_history.rows),
            source_pose_age_sec=None if not self.pose_history.rows else now-self.pose_history.rows[-1].stamp,
            source_pose_generation=self.pose_history.generation,processing_pose_generation=self.pose_generation,
            geometry_calibration_validated=False,ready_for_planning=False,
            occupancy_available=self.object_detector is not None,slots=slots,
            target_preview=self.target_preview,
            cameras={name:dict(input_stamp_sec=s['processed_stamp'],input_age_sec=s['input_age'],
                receive_age_sec=None if s['received'] is None else now_mono-s['received'],
                input_frame_id=s['frame_id'],processed_frames=s['frames'],rejected_frames=s['rejected'],
                status=s['error'] or 'LIVE',markings=len(s['slots']),motion_status=s['motion_status'],
                motion_metrics=s['motion'].metrics,
                pose_alignment=s['pose_alignment'],
                timing_wait_reason=s['timing_wait_reason'],
                temporal=s['accumulation'].report()) for name,s in self.streams.items()})
        self.publisher.publish(String(data=json.dumps(payload,allow_nan=False)))
        status = dict(stamp_sec=now,processing_ms=round(self.latest_ms,2),
            confirmed=sum(c['state']=='MARKING_CONFIRMED' for c in slots),candidates=len(slots),
            temporal_confirmed=sum(c['state']=='MARKING_CONFIRMED' and c.get('temporal_verified',False) for c in slots),
            paint_rechecked=sum(c['observation_source']=='PAINT_RECHECK' for c in slots),
            smoothed=sum(c['geometry_smoothed'] for c in slots),
            selected_preview_id=None if selected is None else selected['id'],
            cameras=payload['cameras'],occupancy='CAMERA_OBJECT_DETECTOR' if self.object_detector is not None else 'UNKNOWN',ready_for_planning=False)
        self.status_publisher.publish(String(data=json.dumps(status,allow_nan=False)))
        canvas = self.render(status)
        if self.image_publisher.get_subscription_count():
            annotated = self.bridge.cv2_to_imgmsg(canvas,encoding='bgr8')
            annotated.header.stamp = self.get_clock().now().to_msg()
            annotated.header.frame_id = 'parking_recognition_mosaic'
            self.image_publisher.publish(annotated)
        if self.output_dir and now_mono-self.last_snapshot >= 5:
            cv2.imwrite(str(self.output_dir/'latest.tmp.png'),canvas)
            (self.output_dir/'latest.tmp.png').replace(self.output_dir/'latest.png')
            for filename,value in (('latest.json',payload),('status.json',status)):
                temporary = self.output_dir/(filename+'.tmp')
                temporary.write_text(json.dumps(value,indent=2,allow_nan=False))
                temporary.replace(self.output_dir/filename)
            self.last_snapshot = now_mono
        if self.display:
            cv2.imshow(self.window,canvas)
            if not self.window_placed:
                cv2.moveWindow(self.window,20,35)
                self.window_placed=True
            if cv2.waitKey(1)&0xff in (27,ord('q')) or cv2.getWindowProperty(self.window,cv2.WND_PROP_VISIBLE)<1:
                self.context.try_shutdown()
        if now_mono-self.last_report >= 5:
            self.get_logger().info(f"markings={status['confirmed']} candidates={len(slots)} processing={self.latest_ms:.1f}ms | "+
                ' '.join(f"{n}={s['error'] or len(s['slots'])}" for n,s in self.streams.items()))
            self.last_report = now_mono

    def render(self,status):
        canvas = np.zeros((760,1290,3),np.uint8)
        items=list(self.streams.items())
        focus=self.focus_camera if self.focus_camera in self.streams else None
        if focus:
            items=[(focus,self.streams[focus])]+[(n,s) for n,s in items if n!=focus]
        for index,(name,s) in enumerate(items):
            if focus:
                x,y,width,height=([(0,0,640,480),(650,0,320,240),(970,0,320,240),
                                  (650,275,320,240),(0,500,240,180)])[index]
            else:
                x,y,width,height=index%3*430,index//3*350,430,323
            if s['overlay'] is not None:
                canvas[y+25:y+25+height,x:x+width] = cv2.resize(s['overlay'],(width,height))
            else:
                cv2.putText(canvas,s['error'] or 'WAITING',(x+15,y+170),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,165,255),1)
            text = f"{name}: {len(s['slots'])} | {s['input_age']*1000:.0f}ms" if s['input_age'] is not None else f'{name}: waiting'
            cv2.putText(canvas,text,(x+8,y+18),cv2.FONT_HERSHEY_SIMPLEX,.49,(240,240,240),1)
        ground_name=focus or 'right';ground=self.streams.get(ground_name)
        if ground and ground['bev'] is not None:
            x,y,width,height=(970,325,320,192) if focus else (860,385,430,258)
            canvas[y:y+height,x:x+width] = cv2.resize(ground['bev'],(width,height))
            cv2.putText(canvas,ground_name.upper()+' - ground estimate',(x+8,y-11),cv2.FONT_HERSHEY_SIMPLEX,.48,(240,240,240),1)
        cv2.putText(canvas,f"Confirmed: {status['confirmed']} | FUSED: {status['temporal_confirmed']} | orange=partial/candidate | partial does not authorize parking",
                    (12,720),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,220,0),1)
        target=self.target_preview['selected_preview']
        footer=(f"Purple=marking PREVIEW {target['id']} ~{target['distance_estimate_m']:.1f}m | " if target else 'No confirmed marking | ')
        mission=self.mission_status
        selection=mission.get('parking_marking_display',{}).get('selection_rejections',[])
        footer=f"{mission.get('mode','WAIT')} | {mission.get('reason','WAIT_MISSION')} | "+(', '.join(selection) if selection else 'Q: close')
        cv2.putText(canvas,footer[:170],
                    (12,747),cv2.FONT_HERSHEY_SIMPLEX,.50,(230,230,230),1)
        return canvas


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sensor-file',required=True)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--output-dir')
    parser.add_argument('--vehicle-weights')
    parser.add_argument('--exclude-camera-id',type=int,nargs='+',default=[5])
    parser.add_argument('--focus-camera',choices=list(CAMERA_NAMES.values()),default='left')
    parser.add_argument('--ground-plane',type=float,nargs=3,metavar=('A','B','C'))
    parser.add_argument('--pose-fusion',action='store_true')
    options,ros_args = parser.parse_known_args(args)
    rclpy.init(args=ros_args)
    node = None
    try:
        node = ParkingDetector(options.sensor_file,not options.headless,options.output_dir,options.vehicle_weights,options.exclude_camera_id,options.focus_camera,options.ground_plane,options.pose_fusion)
        rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if node.display:
                cv2.destroyAllWindows()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=='__main__':
    main()
