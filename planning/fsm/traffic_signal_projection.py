"""Camera association, ROS-free. Body/camera: x forward, y left, z up."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial.transform import Rotation

NAMES = ('red', 'yellow', 'green', 'left_only', 'left_and_green', 'red_yellow')


@dataclass(frozen=True)
class CameraCalibration:
    xyz_m: tuple = (3.589, .006, .444)
    rpy_deg: tuple = (0., 0., 0.)
    width: int = 640
    height: int = 480
    horizontal_fov_deg: float = 90.

    def validate(self):
        if (not all(math.isfinite(float(x)) for x in (*self.xyz_m, *self.rpy_deg, self.horizontal_fov_deg))
                or len(self.xyz_m) != 3 or len(self.rpy_deg) != 3
                or not 1. < self.horizontal_fov_deg < 179. or self.width < 32 or self.height < 32):
            raise ValueError('Invalid camera calibration')

    def project(self, point, position, quaternion):
        self.validate()
        body = Rotation.from_quat(quaternion).inv().apply(np.asarray(point)-position)
        camera = Rotation.from_euler('xyz', self.rpy_deg, degrees=True).inv().apply(body-self.xyz_m)
        if camera[0] <= .1 or np.linalg.norm(camera) > 160.:return None
        f = self.width/(2*math.tan(math.radians(self.horizontal_fov_deg)/2))
        uv = np.array([self.width/2-f*camera[1]/camera[0], self.height/2-f*camera[2]/camera[0]])
        if not (0 <= uv[0] < self.width and 0 <= uv[1] < self.height):return None
        return uv


def associate_signal(detections, signal_ids, all_signals, calibration, position, quaternion, maneuver,
                     minimum_confidence=.5, height_uncertainty_m=0., left_on_green=False):
    """Match against all visible mapped car heads, not a generic image ROI.

    Ambiguous projections never provide a green release. Red takes precedence
    over another matched permission within this controlled signal group.
    """
    projected = {key: uv for key, item in all_signals.items()
                 if (uv := calibration.project(item['point'], position, quaternion)) is not None}
    if not math.isfinite(height_uncertainty_m) or not 0 <= height_uncertainty_m <= 1.5:
        raise ValueError('Invalid signal altitude uncertainty')
    intervals = {}
    for key, center in projected.items():
        bounds = [float(center[1])]
        for offset in (-height_uncertainty_m, height_uncertainty_m):
            point = np.asarray(all_signals[key]['point'], float).copy();point[2] += offset
            uv = calibration.project(point, position, quaternion)
            if uv is not None:bounds.append(float(uv[1]))
        intervals[key] = (min(bounds), max(bounds))
    matched = []
    for item in detections:
        cls = item.get('class_id');confidence = item.get('confidence')
        if type(cls) is not int or not 0 <= cls < 6 or item.get('name') != NAMES[cls]:
            raise ValueError('Invalid traffic class')
        box = np.asarray(item.get('xyxy'), float)
        if box.shape != (4,) or not np.isfinite(box).all() or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('Invalid traffic detection')
        size = box[2:]-box[:2]
        if np.any(size <= 0):raise ValueError('Invalid traffic bounds')
        eff_min_conf = max(.34, minimum_confidence-.15) if cls in (3, 4) else minimum_confidence
        if confidence < eff_min_conf:continue
        center = (box[:2]+box[2:])/2
        ranked = sorted((float(np.hypot(uv[0]-center[0],
            max(intervals[key][0]-center[1], center[1]-intervals[key][1], 0.))), key)
            for key, uv in projected.items())
        # Pixel thresholds were tuned at width 640. Preserve their angular
        # meaning at other resolutions (focal length scales with width).
        scale = calibration.width/640.
        gate = max(8.*scale, min(30.*scale, .75*float(np.max(size))))
        if not ranked or ranked[0][0] > gate:continue
        if len(ranked) > 1 and ranked[1][0]-ranked[0][0] < max(3.*scale, .15*float(np.max(size))):continue
        key = ranked[0][1]
        if key in signal_ids:matched.append(dict(signal_id=key, name=NAMES[cls], confidence=confidence, pixel_error=ranked[0][0],
            center_error_px=float(np.linalg.norm(projected[key]-center)), height_uncertainty_m=height_uncertainty_m))
    if not matched:return 'UNKNOWN', dict(reason='NO_UNAMBIGUOUS_ROUTE_SIGNAL', matches=[])
    names = {x['name'] for x in matched}
    if names & {'red', 'red_yellow', 'yellow'}:
        color = 'STOP';permission_reason = 'STOP_LAMP'
    elif 'left' in maneuver and 'unprotected' not in maneuver:
        color = 'GO' if names & {'left_only', 'left_and_green'} else 'STOP'
        permission_reason = 'LEFT_ARROW_CONFIRMED' if color == 'GO' else 'WAIT_LEFT_ARROW'
        # Opt-in: the detector flips one lit head between 'green' and
        # 'left_and_green'; a plain green (no red/yellow) also permits a left.
        if left_on_green and color == 'STOP' and 'green' in names:
            color = 'GO';permission_reason = 'LEFT_ON_GREEN'
    else:
        color = 'GO' if names & {'green', 'left_and_green'} else 'STOP'
        permission_reason = 'GREEN_CONFIRMED' if color == 'GO' else 'WAIT_GREEN'
    return color, dict(reason='MAPPED_ROUTE_SIGNAL', matches=matched,
        observed_classes=sorted(names), permission_reason=permission_reason)
