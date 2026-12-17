"""Existing OpenCV lane filters exposed as an independent ROS 2 image node."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge, CvBridgeError
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .lane_core import LaneDetector
from .lane_projection import LaneProjection
from .lane_roi import LaneRoiEditor, load_profiles, profile_key, save_profiles, validate_polygon


class LaneDetectorNode(Node):
    def __init__(self):
        super().__init__('lane_detector')
        defaults = dict(show_window=False, image_topic='/camera/image_raw', sensor_file=str(
            Path(get_package_share_directory('morai_camera')) / 'config/camera1_sensor.json'),
            bev_near_m=.8, bev_far_m=5.6, bev_width_m=6.4, ground_z=0.,
            roi_enabled=False, roi_top_ratio=.56, roi_bottom_ratio=.87,
            roi_top_width_ratio=.60, roi_bottom_width_ratio=.98, processing_width=0,
            auto_camera1_resolution=False, smooth_bev_masks=False,
            roi_editor=False, roi_config_file='')
        cfg={k:self.declare_parameter(k,v,ParameterDescriptor(read_only=True)).value for k,v in defaults.items()}
        self.show=cfg['show_window']
        if cfg['roi_editor'] and not self.show:
            raise ValueError('roi_editor requires show_window:=true')
        self.roi_config_file=cfg['roi_config_file']
        self.roi_profiles=load_profiles(self.roi_config_file) if self.roi_config_file else {}
        self.roi_profile=None
        self.roi_polygon=None
        self.roi_editor=LaneRoiEditor() if cfg['roi_editor'] else None
        self.roi_window='Camera 1 - ROI editor (original image)'
        self.processing_width=cfg['processing_width']
        if self.processing_width != 0 and not 320 <= self.processing_width <= 1920:
            raise ValueError('processing_width must be 0 or 320..1920')
        self.display_shape=None
        self.smooth_masks=cfg['smooth_bev_masks']
        self.projection=LaneProjection(cfg['sensor_file'],cfg['bev_near_m'],cfg['bev_far_m'],
                                       cfg['bev_width_m'],cfg['ground_z'])
        self.roi_trapezoid = tuple(cfg[k] for k in ('roi_top_ratio', 'roi_bottom_ratio',
            'roi_top_width_ratio', 'roi_bottom_width_ratio')) if cfg['roi_enabled'] else None
        self.auto_resolution=cfg['auto_camera1_resolution']
        self.reference_camera=self.projection.camera
        self.reference_roi=self.roi_trapezoid
        self.projection_args=(cfg['bev_near_m'],cfg['bev_far_m'],cfg['bev_width_m'],cfg['ground_z'])
        self.detector=self.make_detector();self.bridge=CvBridge()
        self.last_rx=None;self.stale_reported=False
        self.overlay=self.create_publisher(Image,'/camera/lane_overlay',qos_profile_sensor_data)
        self.bev=self.create_publisher(Image,'/camera/lane_bev',qos_profile_sensor_data)
        self.debug=self.create_publisher(Image,'/camera/lane_debug',qos_profile_sensor_data)
        self.result=self.create_publisher(String,'/perception/lane_detection',10)
        self.create_subscription(Image,cfg['image_topic'],self.on_image,qos_profile_sensor_data)
        self.create_timer(.1,self.check_stale)
        self.windows=['MORAI lane detection - Camera 1','Camera 1 - Bird Eye View','Bird Eye + Sliding Windows']
        if self.roi_editor is not None:
            self.windows.append(self.roi_window)
        if self.show:
            for name in self.windows:
                cv2.namedWindow(name,cv2.WINDOW_NORMAL)
                cv2.resizeWindow(name,1280 if name==self.windows[2] else 800,520 if name==self.windows[2] else 600)
            if self.roi_editor is not None:
                cv2.setMouseCallback(self.roi_window,self.roi_editor.mouse)
            self.create_timer(.04,self.update_windows)
        self.get_logger().info(f"Camera 1 calibration: {cfg['sensor_file']}; BEV {cfg['bev_near_m']}-{cfg['bev_far_m']} m")

    def make_detector(self):
        return LaneDetector(projection=self.projection,roi_trapezoid=self.roi_trapezoid,
                            smooth_masks=self.smooth_masks,roi_polygon=self.roi_polygon)

    def prepare_roi(self,frame):
        key=profile_key(*frame.shape[:2])
        if key != self.roi_profile:
            self.roi_profile=key
            self.roi_polygon=self.roi_profiles.get(key)
            self.detector=self.make_detector()
            if self.roi_editor is not None:
                # Display the original input mask; calibration stays independent.
                default_detector=LaneDetector(projection=self.projection,roi_trapezoid=self.roi_trapezoid)
                default_detector.process(frame,detect=False)
                height,width=frame.shape[:2]
                default=validate_polygon(np.clip(default_detector.last_roi_polygon/[width-1,height-1],0,1))
                points=default if self.roi_polygon is None else self.roi_polygon
                self.roi_editor.set_frame(frame,points,default)
        if self.roi_editor is not None:
            self.roi_editor.set_frame(frame)

    def apply_editor_roi(self):
        if self.roi_editor is None:
            return
        pending=self.roi_editor.take_pending()
        if pending is not None:
            self.roi_polygon=validate_polygon(pending)
            self.roi_profiles[self.roi_profile]=self.roi_polygon.copy()
            self.detector=self.make_detector()

    def select_camera1_resolution(self,height,width):
        # Explicit camera-1 profiles only. A 4:3 -> 16:9 change crops the vertical
        # FOV; it is not an anisotropic scale of the old intrinsic matrix.
        aspect=width/height
        if abs(aspect-16/9)<.01:name='camera1_sensor_1080p.json'
        elif abs(aspect-4/3)<.01:name='camera1_sensor.json'
        else:raise ValueError('Unsupported Camera-1 aspect ratio')
        path=Path(get_package_share_directory('morai_camera'))/'config'/name
        if Path(self.projection.sensor_file).resolve()==path.resolve():return
        projection=LaneProjection(path,*self.projection_args)
        roi=self.reference_roi
        if roi is not None:
            reference=self.reference_camera;camera=projection.camera
            def vertical(ratio):
                pixel=(ratio*(reference.height-1)-reference.intrinsic[1,2])
                pixel=pixel*camera.intrinsic[1,1]/reference.intrinsic[1,1]+camera.intrinsic[1,2]
                return float(np.clip(pixel/(camera.height-1),0.,1.))
            roi=(vertical(roi[0]),vertical(roi[1]),roi[2],roi[3])
        self.projection=projection;self.roi_trapezoid=roi
        self.detector=self.make_detector()
        self.get_logger().info(f'Camera 1 input {width}x{height}: selected {name}')

    def on_image(self,msg):
        started=time.monotonic()
        try:
            stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
            if stamp<=0 or abs(self.get_clock().now().nanoseconds/1e9-stamp)>.5:
                self.result.publish(String(data=json.dumps({'status':'STALE_IMAGE','coordinate_system':'bev_pixels',
                                                           'left':None,'right':None,'center':None})))
                return
            frame=self.bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8')
            source_height,source_width=frame.shape[:2]
            if self.auto_resolution:
                self.select_camera1_resolution(source_height,source_width)
            if self.processing_width and source_width>self.processing_width:
                frame=cv2.resize(frame,(self.processing_width,
                    round(source_height*self.processing_width/source_width)),interpolation=cv2.INTER_AREA)
            self.prepare_roi(frame)
            self.apply_editor_roi()
            result,debug=self.detector.process(frame)
        except (CvBridgeError,cv2.error,ValueError) as error:
            self.get_logger().warning('Invalid camera image: '+str(error));return
        self.last_rx=time.monotonic();self.stale_reported=False
        for publisher,image in ((self.overlay,result),(self.bev,self.detector.last_bev),(self.debug,debug)):
            output=self.bridge.cv2_to_imgmsg(image,encoding='bgr8');output.header=msg.header;publisher.publish(output)
        def curve(fit):
            if fit is None:return None
            return {'coefficients':fit[0].tolist(),'y_min':int(fit[1]),'y_max':int(fit[2])}
        payload={'stamp':{'sec':msg.header.stamp.sec,'nanosec':msg.header.stamp.nanosec},
                 'frame_id':msg.header.frame_id,'coordinate_system':'bev_pixels',
                 'image_width':frame.shape[1],'image_height':frame.shape[0],
                 'source_image_width':source_width,'source_image_height':source_height,
                 'processing_ms':(time.monotonic()-started)*1000.,
                 'smooth_bev_masks':self.smooth_masks,
                 'bev':self.projection.metadata(*frame.shape[:2]),
                 'roi':{'mode':'polygon' if self.roi_polygon is not None else ('trapezoid' if self.roi_trapezoid is not None else 'calibrated_bev'),
                        'config_file':self.roi_config_file,
                        'polygon_pixels':self.detector.last_roi_polygon.tolist()},
                 'status':self.detector.last_center_status,
                 'left':curve(self.detector.last_fits[0]),'right':curve(self.detector.last_fits[1]),
                 'center':curve(self.detector.center)}
        self.result.publish(String(data=json.dumps(payload)))
        if self.show:
            if self.display_shape!=frame.shape[:2]:
                for name,picture in zip(self.windows,(result,self.detector.last_bev,debug)):
                    target_width=1280 if name==self.windows[2] else 800
                    cv2.resizeWindow(name,target_width,round(target_width*picture.shape[0]/picture.shape[1]))
                if self.roi_editor is not None:
                    cv2.resizeWindow(self.roi_window,800,round(800*frame.shape[0]/frame.shape[1]))
                self.display_shape=frame.shape[:2]
            for name,picture in zip(self.windows,(result,self.detector.last_bev,debug)):
                cv2.imshow(name,picture)
            if self.roi_editor is not None:
                cv2.imshow(self.roi_window,self.roi_editor.render())

    def update_windows(self):
        self.apply_editor_roi()
        if self.last_rx is None or time.monotonic()-self.last_rx>.3:
            if self.roi_editor is not None:
                self.roi_editor.suspend()
            canvas=np.zeros((480,640,3),np.uint8)
            text='WAITING FOR CAMERA 1' if self.last_rx is None else 'CAMERA 1 STREAM LOST'
            cv2.putText(canvas,text,(35,230),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,210,255),2)
            for name in self.windows:cv2.imshow(name,canvas)
        elif self.roi_editor is not None:
            cv2.imshow(self.roi_window,self.roi_editor.render())
        key=cv2.waitKey(1)&0xff
        if self.roi_editor is not None:
            if key == ord('r'):
                self.roi_editor.reset()
                self.apply_editor_roi()
            elif key == ord('s') and self.roi_profile is not None:
                self.apply_editor_roi()
                if not self.roi_config_file:
                    self.roi_editor.message='Set roi_config_file to save the ROI'
                else:
                    # Saving the unedited default should also make it persistent.
                    try:
                        points=validate_polygon(self.roi_editor.points)
                        self.roi_profiles[self.roi_profile]=points
                        save_profiles(self.roi_config_file,self.roi_profiles)
                        self.roi_editor.message='SAVED - restored automatically next time'
                        self.get_logger().info(f'Camera 1 ROI saved: {self.roi_config_file}')
                    except (OSError,ValueError) as error:
                        self.roi_editor.message='SAVE FAILED - see terminal'
                        self.get_logger().error(f'Cannot save Camera 1 ROI: {error}')
        if key in (ord('q'),27) or any(
                cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1 for name in self.windows):
            self.context.try_shutdown()

    def check_stale(self):
        if self.last_rx is None or (not self.stale_reported and time.monotonic()-self.last_rx>.3):
            status='WAITING' if self.last_rx is None else 'STALE'
            self.result.publish(String(data=json.dumps({'status':status,'coordinate_system':'bev_pixels',
                                                       'left':None,'right':None,'center':None})))
            if self.last_rx is not None:
                self.detector=self.make_detector()
                self.stale_reported=True

    def destroy_node(self):
        if self.show:
            for name in self.windows:cv2.destroyWindow(name)
        return super().destroy_node()


def main(args=None):
    raise SystemExit('1번 카메라 차선 인식은 제거됐습니다. ./run_camera5_center_test.sh를 사용하세요.')
