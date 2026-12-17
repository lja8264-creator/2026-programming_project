"""Bounded simulator lane trial. No map, global route, or ego pose is consumed."""
from dataclasses import dataclass
import math

import numpy as np

from morai_common.safety import VehicleEnvelope, braking_envelope


@dataclass(frozen=True)
class TrialConfig:
    speed_kmh: float = 40.
    lookahead_m: float = 6.
    wheelbase: float = 2.7
    camera_x: float = 3.589
    camera_y: float = .006
    max_angle_deg: float = 8.
    lane_age_s: float = .3
    lidar_age_s: float = .4
    state_age_s: float = .3

    def validate(self):
        if not all(math.isfinite(v) for v in self.__dict__.values()):
            raise ValueError('Nonfinite trial settings')
        if not (0 < self.speed_kmh <= 40 and 4 <= self.lookahead_m <= 8
                and 1 < self.wheelbase < 4 and 0 < self.max_angle_deg <= 8
                and 0 < self.lane_age_s <= .3 and 0 < self.lidar_age_s <= .5
                and 0 < self.state_age_s <= .3):
            raise ValueError('Trial limits exceeded')


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec / 1e9


def require_fresh(stamp, now, limit, name):
    if not math.isfinite(stamp) or stamp <= 0 or not 0 <= now-stamp <= limit:
        raise ValueError(name + '_STALE')


def lane_geometry(data, now, cfg):
    """Pure Pursuit target in base_link, using only calibrated camera pixels."""
    if not isinstance(data, dict) or data.get('status') != 'detected':
        raise ValueError('LANE_NOT_DETECTED')
    stamp = data['stamp']['sec'] + data['stamp']['nanosec']/1e9
    require_fresh(stamp, now, cfg.lane_age_s, 'CAMERA')
    if data.get('frame_id') != 'Camera-1' or data.get('coordinate_system') != 'bev_pixels':
        raise ValueError('LANE_FRAME')
    bev = data['bev']; height = data['image_height']; width = data['image_width']
    if (bev.get('camera_id') != 1 or bev.get('origin') != 'camera_ground_projection'
            or bev.get('ground_reference') != 'saved_sensor_origin_horizontal_plane'):
        raise ValueError('LANE_CALIBRATION')
    near, far, span = [float(bev[k]) for k in ('near_m', 'far_m', 'width_m')]
    if (not np.isfinite([near, far, span, width, height]).all()
            or not (0 < near < far <= 12 and 0 < span <= 10 and width >= 2 and height >= 2)):
        raise ValueError('LANE_BOUNDS')
    fits = []
    for key in ('left', 'right', 'center'):
        fit = data[key]; coef = np.asarray(fit['coefficients'], float)
        lo, hi = float(fit['y_min']), float(fit['y_max'])
        if coef.shape != (3,) or not np.isfinite(np.r_[coef, lo, hi]).all() or not 0 <= lo < hi < height:
            raise ValueError('LANE_CURVE')
        fits.append((coef, lo, hi))
    lo = max(v[1] for v in fits); hi = min(v[2] for v in fits)
    if hi-lo < .25*(height-1):
        raise ValueError('LANE_SUPPORT')
    rows = np.linspace(lo, hi, 20)/(height-1)
    left, right, center = [np.polyval(v[0], rows) for v in fits]
    lane_width = (right-left)*span/(width-1)
    if (not np.isfinite(np.r_[left, right, center]).all()
            or np.any(left < 0) or np.any(right >= width)
            or np.any(center <= left) or np.any(center >= right)
            or np.any(lane_width < 1.8) or np.any(lane_width > 4.5)
            or np.ptp(lane_width) > .8
            or np.max(np.abs(center-(left+right)/2))*span/(width-1) > .2):
        raise ValueError('LANE_PAIR_GEOMETRY')
    # No extrapolation beyond currently observed lane support.
    row = (far-(cfg.lookahead_m-cfg.camera_x))/(far-near)*(height-1)
    if not lo <= row <= hi:
        raise ValueError('LANE_LOOKAHEAD_UNOBSERVED')
    pixel = float(np.polyval(fits[2][0], row/(height-1)))
    lateral = cfg.camera_y + (.5-pixel/(width-1))*span
    derivative = float(np.polyval(np.polyder(fits[2][0]), row/(height-1)))
    heading = math.atan(derivative*span/((width-1)*(far-near)))
    angle = math.atan2(2*cfg.wheelbase*lateral, cfg.lookahead_m**2+lateral**2)
    if abs(lateral) > .8 or abs(heading) > math.radians(12) or abs(angle) > math.radians(cfg.max_angle_deg):
        raise ValueError('STRAIGHT_TRIAL_LIMIT')
    return dict(angle=angle, lateral_m=lateral, heading_deg=math.degrees(heading),
                lane_width_m=float(np.median(lane_width)), camera_stamp=stamp)


def lidar_objects(message, now, cfg):
    require_fresh(stamp_seconds(message.header.stamp), now, cfg.lidar_age_s, 'LIDAR')
    if (message.header.frame_id != 'base_link' or not message.valid or message.status != 'OK'
            or message.input_point_count < 100):
        raise ValueError('LIDAR_INVALID')
    if len(message.objects) > 200:
        raise ValueError('LIDAR_OBJECT_LIMIT')
    objects = []
    for item in message.objects:
        center = np.array([item.center.x, item.center.y, item.center.z])
        size = np.array([item.size.x, item.size.y, item.size.z])
        q = item.orientation; quat = np.array([q.x, q.y, q.z, q.w])
        if not np.isfinite(np.r_[center, size, quat]).all() or np.any(size < 0) or not .98 <= quat@quat <= 1.02:
            raise ValueError('LIDAR_OBJECT_INVALID')
        # Ground is approximately -0.5m in base_link. Never ignore an object
        # merely because the detector labels it a low surface.
        if center[2]+size[2]/2 < -.35 or center[2]-size[2]/2 > 2.:
            continue
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        objects.append(dict(id=item.id, center=center, size=size, yaw=yaw,
                            velocity=np.zeros(2), velocity_uncertainty=.3))
    return objects


def evaluate(lane, lidar, state, now, cfg, *, angle_override=None):
    """Fail closed on missing inputs. Position/yaw/global paths are never read."""
    result = dict(ready=False, reason='WAITING', speed_mps=0., angle=0.)
    try:
        cfg.validate()
        if state is None or state.status != 1 or state.child_frame_id != 'base_link':
            raise ValueError('VEHICLE_STATE_INVALID')
        require_fresh(stamp_seconds(state.header.stamp), now, cfg.state_age_s, 'VEHICLE')
        speed = float(state.twist.linear.x)
        if state.status_packet_length not in (181, 245) or not math.isfinite(speed) or not -.05 <= speed <= cfg.speed_kmh/3.6+2.:
            raise ValueError('VEHICLE_SPEED_OR_LAYOUT')
        geometry = lane_geometry(lane, now, cfg)
        result.update(geometry)
        if lidar is None:
            raise ValueError('LIDAR_MISSING')
        objects = lidar_objects(lidar, now, cfg)
        # Forty is a target ceiling, not permission to enter a tight curve at it.
        curvature = abs(math.tan(geometry['angle'])/cfg.wheelbase)
        requested = min(cfg.speed_kmh/3.6, math.sqrt(1.5/max(curvature, 1e-6)))
        angles = [0., geometry['angle']]
        if angle_override is not None:
            if not math.isfinite(angle_override) or abs(angle_override) > math.radians(cfg.max_angle_deg):
                raise ValueError('ACTUATOR_STEERING_LIMIT')
            angles.append(angle_override)
        checks = [braking_envelope([0., 0., 0., max(0., speed)], objects,
                  VehicleEnvelope(margin=.2), requested, math.tan(angle)/cfg.wheelbase,
                  now-stamp_seconds(lidar.header.stamp), reaction=.4, deceleration=2., clearance=1.5)
                  for angle in angles]
        distance = min((v['clearance_m'] for v in checks if v['clearance_m'] is not None), default=None)
        result.update(clearance_m=distance, object_count=len(objects), measured_speed_mps=speed)
        cap = min(v['speed_cap_mps'] for v in checks)
        if any(v['emergency'] for v in checks) or cap < .3:
            raise ValueError('LIDAR_OBSTACLE_STOP')
        result.update(ready=True, reason='READY', speed_mps=cap,
                      speed_limit_reason='LIDAR_BRAKING_DISTANCE' if cap < requested-.01 else 'LANE_CURVATURE' if requested < cfg.speed_kmh/3.6-.01 else 'TARGET')
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
        result.update(ready=False, reason=str(error) or type(error).__name__, speed_mps=0., angle=0.)
    return result
