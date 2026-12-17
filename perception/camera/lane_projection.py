"""Camera-1 ground homography using the saved MORAI pinhole calibration."""
import json
from pathlib import Path

import cv2
import numpy as np

from .parking_core import load_cameras


class LaneProjection:
    def __init__(self, sensor_file, near=.8, far=5.6, width=6.4, ground_z=0.):
        self.sensor_file = str(Path(sensor_file).resolve())
        sensors = json.loads(Path(sensor_file).read_text())['cameraList']
        matches = [s for s in sensors if s['m_SensorUniqueID'] == 1]
        if len(matches) != 1:
            raise ValueError('Sensor file must contain exactly one camera 1')
        self.port = int(matches[0]['cc']['udpConfig']['destinationPort'])
        self.camera = load_cameras(sensor_file)['front_original']
        if not np.isfinite([near, far, width, ground_z]).all() or not (0 < near < far and width > 0):
            raise ValueError('Invalid lane BEV bounds')
        if self.camera.position[2] <= ground_z:
            raise ValueError('Ground must be below camera 1')
        self.near, self.far, self.width, self.ground_z = near, far, width, ground_z
        self._shape = None

    def prepare(self, height, width):
        if self._shape == (height, width):
            return
        if height < 2 or width < 2 or abs(width / height - self.camera.width / self.camera.height) > .01:
            raise ValueError('Camera-1 image aspect ratio does not match sensor calibration')
        forward = np.array([np.cos(self.camera.yaw), np.sin(self.camera.yaw)])
        left = np.array([-forward[1], forward[0]])
        # BEV: top is far ahead, left is vehicle left. Ground origin is the
        # saved vehicle sensor origin, with a configurable horizontal plane.
        distances = np.array([self.far, self.far, self.near, self.near])
        lateral = np.array([1, -1, -1, 1]) * self.width / 2
        ground = self.camera.position[:2] + distances[:, None] * forward + lateral[:, None] * left
        pixels, valid = self.camera.project(ground, [0., 0., self.ground_z])
        if not valid.all() or not np.isfinite(pixels).all():
            raise ValueError('Lane BEV corners must be in front of camera 1')
        pixels *= [width / self.camera.width, height / self.camera.height]
        self.source = pixels.astype(np.float32)
        dst = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
        self.matrix = cv2.getPerspectiveTransform(self.source, dst)
        self.inverse = cv2.getPerspectiveTransform(dst, self.source)
        self.visible = cv2.warpPerspective(np.full((height, width), 255, np.uint8),
            self.matrix, (width, height), flags=cv2.INTER_NEAREST)
        self.roi = cv2.warpPerspective(np.full((height, width), 255, np.uint8),
            self.inverse, (width, height), flags=cv2.INTER_NEAREST)
        ys = np.flatnonzero(self.roi.any(axis=1))
        if not len(ys):
            raise ValueError('Lane BEV has no visible road pixels')
        self.crop_top = int(ys[0])
        self._shape = (height, width)

    def metadata(self, height, width):
        return dict(camera_id=1, sensor_file=self.sensor_file, ground_z=self.ground_z,
            ground_reference='saved_sensor_origin_horizontal_plane',
            near_m=self.near, far_m=self.far, width_m=self.width,
            lateral_m_per_pixel=self.width / (width-1),
            forward_m_per_pixel=(self.far-self.near) / (height-1),
            origin='camera_ground_projection', axes='u right, v backward; top far, bottom near',
            curve_equation='u=a*(v/(height-1))^2+b*(v/(height-1))+c')
