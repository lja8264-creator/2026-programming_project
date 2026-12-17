"""Camera-5 adapter, isolated topics/ROI/calibration; no Camera-1 substitution."""
import copy,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from cv_bridge import CvBridge,CvBridgeError
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data,QoSProfile,ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool,String
from rclpy.qos import DurabilityPolicy
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from morai_camera.lane_roi import LaneRoiEditor,validate_polygon
from morai_navigation.common import run
from camera5_projection import Camera5Projection,AttitudeHistory
from camera5_detector import Camera5LaneDetector
from far_node import FarLaneNode
from bev_display import comparison_view,camera5_road_visibility

HERE=Path(__file__).resolve().parent


class Camera5RoiEditor(LaneRoiEditor):
    def render(self):
        result=super().render()
        if result is not None:
            cv2.rectangle(result,(0,0),(result.shape[1],65),(25,25,25),-1)
            for i,label in enumerate(('CAMERA 5 - ROI: drag yellow handles',self.message)):
                cv2.putText(result,label,(10,24+i*26),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
        return result


def load_roi(path):
    if not path or not Path(path).exists():return {}
    data=json.loads(Path(path).read_text())
    if data.get('camera_id')!=5 or data.get('version')!=1:raise ValueError('Camera-5 ROI file required')
    return {k:validate_polygon(v)for k,v in data['profiles'].items()}


def save_roi(path,profiles):
    import os,tempfile
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix=target.name+'.',dir=target.parent)
    try:
        with os.fdopen(fd,'w')as f:
            json.dump(dict(version=1,camera_id=5,profiles={k:validate_polygon(v).tolist()for k,v in profiles.items()}),f,indent=2,allow_nan=False)
            f.flush();os.fsync(f.fileno())
        os.replace(temp,target)
    finally:
        if os.path.exists(temp):os.unlink(temp)


class Camera5LaneNode(FarLaneNode):
    def __init__(self):
        # Explicit adapter setup avoids constructing or relabelling Camera-1
        # calibration. Image processing/display methods are shared read-only.
        Node.__init__(self,'camera5_lane_detector')
        # Fixed-frame profiling: 8 workers retain native-HD throughput while
        # leaving CPU capacity for MORAI; one worker was measurably slower.
        cv2.setNumThreads(8)
        defaults=dict(right_offset_m=.10,show_window=False,image_topic='/camera5/image_raw',sensor_file=str(HERE/'config/camera5_sensor.json'),
            bev_near_m=.8,bev_far_m=20.,bev_width_m=8.,ground_z=0.,processing_width=1920,
            auto_camera1_resolution=True,smooth_bev_masks=True,roi_enabled=False,roi_editor=False,
            roi_config_file=str(HERE.parents[1]/'config/camera5_lane_far_roi.json'))
        cfg={k:self.declare_parameter(k,v,ParameterDescriptor(read_only=True)).value for k,v in defaults.items()}
        self.show=cfg['show_window']
        self.right_offset_m=float(cfg['right_offset_m'])
        if not 0 <= self.right_offset_m <= .20:
            raise ValueError('right_offset_m must be between 0 and 0.20 metres')
        if cfg['roi_editor']and not self.show:raise ValueError('ROI editor requires show_window')
        self.roi_config_file=cfg['roi_config_file'];self.roi_profiles=load_roi(self.roi_config_file)
        self.roi_profile=None;self.roi_polygon=None;self.roi_trapezoid=None
        self.roi_editor=Camera5RoiEditor()if cfg['roi_editor']else None
        self.roi_window='Camera 5 - ROI editor (original image)'
        self.processing_width=cfg['processing_width'];self.display_shape=None
        self.smooth_masks=cfg['smooth_bev_masks'];self.auto_resolution=cfg['auto_camera1_resolution']
        self.projection_args=tuple(cfg[k]for k in ('bev_near_m','bev_far_m','bev_width_m','ground_z'))
        self.projection=Camera5Projection(cfg['sensor_file'],*self.projection_args)
        self.reference_camera=self.projection.camera;self.reference_roi=None
        self.detector=self.make_detector();self.bridge=CvBridge();self.last_rx=None;self.stale_reported=False
        self.attitude=AttitudeHistory()
        self.vehicle_attitude_seen=False;self.pending_image=None;self.pending_received=0.
        self.last_vehicle_pose=None
        self.sync_waits=0;self.sync_expired=0;self.pending_waited=False;self.sync_reason=None
        for attr,topic in [('overlay','lane_overlay'),('bev','lane_bev'),('debug','lane_debug'),
                           ('metric_pub','lane_bev_metric'),('metric_masks_pub','lane_masks_metric'),('windows_pub','lane_windows_metric')]:
            setattr(self,attr,self.create_publisher(Image,'/camera5/'+topic,qos_profile_sensor_data))
        self.result=self.create_publisher(String,'/camera5/lane_detection',
            QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
        self.image_topic=cfg['image_topic'];self.image_sub=None;self.processing_enabled=True
        self.image_sub=self.create_subscription(Image,self.image_topic,self.on_image,QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
        # 2026-12-17: tunnel_lane_mux idles the lane processing away from the tunnel (~1.8 cores on the
        # highway). Idle = no image subscription at all (no 1080p decode); the receiver keeps the camera
        # link. Without any message (standalone use) processing stays on.
        self.create_subscription(Bool,'/tunnel_lane/detector_enable',self.on_enable,
            QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_vehicle_state,
            QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_timer(.1,self.check_stale)
        self.create_timer(.01,self.process_pending_image)
        self.windows=['Camera 5 - Sliding Windows']
        if self.roi_editor is not None:self.windows.append(self.roi_window)
        self.metric_shape=None;self.last_metric_at=0.
        self.visual_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='camera5_display')
        self.visual_future=None
        self.create_timer(.04,self.flush_visualization)
        if self.show:
            for name in self.windows:cv2.namedWindow(name,cv2.WINDOW_NORMAL);cv2.resizeWindow(name,800,600)
            if self.roi_editor is not None:cv2.setMouseCallback(self.roi_window,self.roi_editor.mouse)
            self.create_timer(.04,self.update_windows)
        self.get_logger().info(f'Camera-5 only: {cfg["image_topic"]}; calibration {self.projection.sensor_file}')

    def tracking_center(self, width):
        if self.detector.center is None:
            return None
        coefficients, low, high = self.detector.center
        target = coefficients.copy()
        target[-1] += self.right_offset_m * (width - 1) / self.projection.width
        return target, low, high

    def make_detector(self):
        return Camera5LaneDetector(projection=self.projection,roi_trapezoid=self.roi_trapezoid,
            smooth_masks=self.smooth_masks,roi_polygon=self.roi_polygon)

    def on_vehicle_state(self,msg):
        if msg.status!=CmdAndPoseVel.VALID or not msg.header.frame_id:return
        self.vehicle_attitude_seen=True
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        key=(msg.map_id,msg.header.frame_id)
        position=np.array([msg.pose.position.x,msg.pose.position.y])
        previous=self.last_vehicle_pose
        if previous is not None:
            time,old_position,old_key=previous;dt=stamp-time
            if dt>0 and(key!=old_key or np.linalg.norm(position-old_position)>max(2.,abs(msg.twist.linear.x)*dt+1.)):
                self.detector=self.make_detector();self.pending_image=None
        if previous is None or stamp>previous[0]:self.last_vehicle_pose=(stamp,position,key)
        q=msg.pose.orientation
        self.attitude.add(stamp,[q.x,q.y,q.z,q.w],key)

    def select_camera1_resolution(self,height,width):
        # The shared image callback calls this legacy method name. Selection
        # here always uses Camera-5 intrinsics and Camera-5 mounting geometry.
        ratio=width/height
        if abs(ratio-4/3)<.01:name='camera5_sensor.json'
        elif abs(ratio-16/9)<.01:name='camera5_sensor_1080p.json'
        else:raise ValueError('Unsupported Camera-5 aspect ratio')
        source=HERE/'config'/name
        if Path(self.projection.sensor_file)==source:return
        self.projection=Camera5Projection(source,*self.projection_args)
        self.detector=self.make_detector()

    def on_image(self,msg):
        if msg.header.frame_id!='Camera-5':return
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        age=self.get_clock().now().nanoseconds/1e9-stamp
        # Ignore an already expired queued image. A fresh accepted result keeps
        # its original deadline; check_stale/consumer watchdogs expire it.
        if stamp<=0 or not 0<=age<=.5:return
        self.pending_image=msg;self.pending_received=time.monotonic();self.pending_waited=False
        self.process_pending_image()

    def process_pending_image(self):
        msg=self.pending_image
        if msg is None:return
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        age=self.get_clock().now().nanoseconds/1e9-stamp
        if not 0<=age<=.5:
            self.pending_image=None;self.sync_expired+=1;self.sync_reason='IMAGE_EXPIRED_WHILE_WAITING'
            return
        angles=None;pose_stamp=None
        if self.vehicle_attitude_seen or self.attitude.samples:
            try:angles,pose_stamp=self.attitude.at(stamp,require_bracket=True)
            except ValueError as error:
                # A queued pose callback commonly follows the image callback.
                # Keep only the newest image and retry after that callback;
                # never extend the original image's 0.5s deadline.
                self.sync_reason=str(error)
                if not self.pending_waited:self.sync_waits+=1;self.pending_waited=True
                return
        self.pending_image=None;self.sync_reason=None
        self.process_image(msg,angles,pose_stamp,time.monotonic()-self.pending_received)

    def process_image(self,msg,angles,pose_stamp,wait_s):
        started=time.monotonic()
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        try:
            frame=self.bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')
            source_height,source_width=frame.shape[:2]
            if self.auto_resolution:self.select_camera1_resolution(source_height,source_width)
            if angles is not None:self.projection.set_attitude(*angles,pose_stamp)
            if self.processing_width and source_width>self.processing_width:
                frame=cv2.resize(frame,(self.processing_width,
                    round(source_height*self.processing_width/source_width)),interpolation=cv2.INTER_AREA)
            self.prepare_roi(frame);self.apply_editor_roi()
            # Debug panels only when this frame will be shown or published (see schedule_visualization).
            self.detector.debug_panels=self.debug_panels_wanted()
            overlay,debug=self.detector.process(frame)
        except (CvBridgeError,cv2.error,ValueError)as error:
            self.get_logger().warning('Invalid Camera-5 image: '+str(error));return
        self.last_rx=time.monotonic();self.stale_reported=False
        self.last_source_stamp=stamp
        def curve(fit):
            if fit is None:return None
            return dict(coefficients=fit[0].tolist(),y_min=int(fit[1]),y_max=int(fit[2]))
        payload=dict(stamp=dict(sec=msg.header.stamp.sec,nanosec=msg.header.stamp.nanosec),
            frame_id=msg.header.frame_id,coordinate_system='bev_pixels',
            image_width=frame.shape[1],image_height=frame.shape[0],
            source_image_width=source_width,source_image_height=source_height,
            processing_ms=(time.monotonic()-started)*1000.,smooth_bev_masks=self.smooth_masks,
            synchronization=dict(wait_s=wait_s,waited_frames=self.sync_waits,expired_frames=self.sync_expired,
                latest_pose_stamp_s=self.attitude.samples[-1][0]if self.attitude.samples else None,
                pose_input=dict(self.attitude.audit)),
            bev=self.projection.metadata(*frame.shape[:2]),
            roi=dict(mode='polygon'if self.roi_polygon is not None else 'calibrated_bev',
                config_file=self.roi_config_file,polygon_pixels=self.detector.last_roi_polygon.tolist()),
            status=self.detector.last_center_status,left=curve(self.detector.last_fits[0]),
            right=curve(self.detector.last_fits[1]),center=curve(self.tracking_center(frame.shape[1])),right_offset_m=self.right_offset_m)
        # Control data goes first. Avoid serializing multi-megabyte diagnostic
        # images when nobody subscribes, and keep GUI work after publication.
        self.result.publish(String(data=json.dumps(payload)))
        for publisher,image in ((self.overlay,overlay),(self.bev,self.detector.last_bev),(self.debug,debug)):
            if image is not None and publisher.get_subscription_count():
                output=self.bridge.cv2_to_imgmsg(image,encoding='bgr8');output.header=msg.header
                publisher.publish(output)
        self.schedule_visualization(msg.header)

    def visualization_needs(self):
        needs=tuple(self.show or publisher.get_subscription_count()>0
            for publisher in (self.metric_pub,self.metric_masks_pub,self.windows_pub))
        # The masks view is a diagnostic topic, not one of the GUI windows.
        return (self.metric_pub.get_subscription_count()>0,self.metric_masks_pub.get_subscription_count()>0,needs[2])

    def debug_panels_wanted(self):
        if self.debug.get_subscription_count()>0:return True
        needs=self.visualization_needs()
        return((needs[1]or needs[2])and self.visual_future is None
               and time.monotonic()-self.last_metric_at>=.25)

    def schedule_visualization(self,header):
        needs=self.visualization_needs()
        now=time.monotonic()
        if not any(needs)or self.visual_future is not None or now-self.last_metric_at<.25:return
        # Masks/windows views read the debug panels; wait for a frame that built them.
        if(needs[1]or needs[2])and getattr(self.detector,'last_debug',True)is None:return
        self.last_metric_at=now
        # Completed detector arrays are replaced on the next frame rather than
        # modified in place. A snapshot retains this frame's fits and images.
        snapshot=copy.copy(self.detector)
        if getattr(snapshot,"center",None) is not None:
            snapshot.center=self.tracking_center(snapshot.last_source.shape[1])
        # Attitude updates replace the next frame's projection matrices.
        # The asynchronous display must keep THIS frame's projection.
        snapshot.projection=copy.copy(self.detector.projection)
        self.visual_future=self.visual_worker.submit(self.build_visualization,snapshot,header,needs)

    @staticmethod
    def build_visualization(snapshot,header,needs):
        # No Qt/window calls in this worker. Expensive display-only warps and
        # outline enhancement cannot block the recognition/result callback.
        snapshot.display_source_visibility=camera5_road_visibility(snapshot.last_source.shape,snapshot.projection.camera)
        pictures=tuple(comparison_view(snapshot,masks=i==1,windows=i==2)if needed else None
            for i,needed in enumerate(needs))
        return header,snapshot.last_overlay,pictures

    def flush_visualization(self):
        future=self.visual_future
        if future is None or not future.done():return
        self.visual_future=None
        try:header,overlay,pictures=future.result()
        except (ValueError,cv2.error)as error:
            self.get_logger().warning('Camera-5 display error: '+str(error));return
        metric,masks,windows=pictures
        for publisher,picture in zip((self.metric_pub,self.metric_masks_pub,self.windows_pub),pictures):
            if picture is not None and publisher.get_subscription_count():
                output=self.bridge.cv2_to_imgmsg(picture,encoding='bgr8');output.header=header
                publisher.publish(output)
        if not self.show or windows is None:return
        if self.metric_shape != windows.shape[:2]:
            height=min(720,windows.shape[0])
            cv2.resizeWindow(self.windows[0],round(height*windows.shape[1]/windows.shape[0]),height)
            self.metric_shape=windows.shape[:2]
        cv2.imshow(self.windows[0],windows)

    def on_enable(self,msg):
        on=bool(msg.data)
        if on==self.processing_enabled:return
        self.processing_enabled=on
        if on and self.image_sub is None:
            self.image_sub=self.create_subscription(Image,self.image_topic,self.on_image,
                QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
        elif not on and self.image_sub is not None:
            self.destroy_subscription(self.image_sub);self.image_sub=None;self.pending_image=None
        self.get_logger().info('Camera-5 lane processing '+('ON'if on else 'IDLE (camera link kept by the receiver)'))

    def check_stale(self):
        # Match the source-camera deadline used by controller and actuator.
        # The inherited 0.3s receipt timer revoked still-valid HD observations.
        now=self.get_clock().now().nanoseconds/1e9
        expired=(self.last_rx is None or now-getattr(self,'last_source_stamp',0.)>.5)
        if expired and not self.stale_reported:
            self.result.publish(String(data=json.dumps(dict(status='WAITING'if self.last_rx is None else 'STALE',
                coordinate_system='bev_pixels',left=None,right=None,center=None,
                synchronization=dict(reason=self.sync_reason,pose_input=dict(self.attitude.audit))))))
            if self.last_rx is not None:self.detector=self.make_detector()
            self.stale_reported=True

    def update_windows(self):
        self.apply_editor_roi()
        if self.last_rx is None or time.monotonic()-self.last_rx>.3:
            if self.roi_editor is not None:self.roi_editor.suspend()
            canvas=np.zeros((480,640,3),np.uint8)
            cv2.putText(canvas,'WAITING FOR CAMERA 5'if self.processing_enabled else 'LANE PROCESSING IDLE (far from tunnel)',
                (35,230),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,210,255),2)
            for name in self.windows:cv2.imshow(name,canvas)
        elif self.roi_editor is not None:cv2.imshow(self.roi_window,self.roi_editor.render())
        key=cv2.waitKey(1)&255
        if self.roi_editor is not None:
            if key==ord('r'):self.roi_editor.reset();self.apply_editor_roi()
            elif key==ord('s')and self.roi_profile is not None:
                self.apply_editor_roi()
                try:
                    self.roi_profiles[self.roi_profile]=validate_polygon(self.roi_editor.points)
                    save_roi(self.roi_config_file,self.roi_profiles);self.roi_editor.message='Camera-5 ROI SAVED'
                except (OSError,ValueError)as error:self.roi_editor.message='SAVE FAILED';self.get_logger().error(str(error))
        if key in (ord('q'),27)or any(cv2.getWindowProperty(n,cv2.WND_PROP_VISIBLE)<1 for n in self.windows):self.context.try_shutdown()

    def destroy_node(self):
        self.visual_worker.shutdown(wait=True,cancel_futures=True)
        return super().destroy_node()


if __name__=='__main__':run(Camera5LaneNode)
