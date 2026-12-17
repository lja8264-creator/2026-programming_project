"""Local MORAI replay of the recorded KATRI accident maneuver (objects 3 and 14).

Only the simulator tracker consumes the replay plan. The normal executor still
publishes its own verdict. Contact with the recorded accident car is observable
during replay and is never reported as collision-free passage.
"""
import os
import socket
import struct
import time

import numpy as np

from morai_navigation.speed_profile import route_speed_limit
from morai_navigation.plan_contract import GLOBAL_RETURN_STATUS, SMOOTH_RETURN_STATUS
from nav_msgs.msg import Path
from vehicle_state_interface_msgs.msg import LocalPlan
from .connector import crop_committed
from .geometry import angle_delta


TOPIC = '/morai_sim/accident_replay/local_plan'
ACTORS = {3: (138.0, 1384.6), 14: (139.4, 1389.0)}
ENTRY = (137.34, 1374.53)
RETURNS = {'ACCIDENT_RETURN', 'RETURN_GLOBAL', GLOBAL_RETURN_STATUS, SMOOTH_RETURN_STATUS}


def recorded_layout(objects):
    by_id = {o['id']: o for o in objects}
    for source, xy in ACTORS.items():
        actor = by_id.get(0x40000000 + source)
        if (actor is None or actor['source_id'] != source or
                np.linalg.norm(actor['center'][:2] - xy) > .8 or
                np.linalg.norm(actor['velocity']) >= .1):
            return False
    return True


def other_obstacles(objects):
    # Exclude the two recorded fixtures and their stationary LiDAR returns only
    # from this simulator experiment. Keep the original scene for rear admission.
    actors = {o['id']: o for o in objects if o['id'] in (0x40000003, 0x4000000e)}
    keep = []
    for o in objects:
        if o['id'] in actors:
            continue
        if (o['id'] < 0x40000000 and o.get('merge_direction_verified')
                and np.linalg.norm(o['velocity']) < .1):
            for actor in actors.values():
                delta = o['center'][:2] - actor['center'][:2]
                c, s = np.cos(actor['yaw']), np.sin(actor['yaw'])
                relative = np.array([c*delta[0]+s*delta[1], -s*delta[0]+c*delta[1]])
                if np.all(np.abs(relative) <= actor['size'][:2]/2 + .25):
                    break
            else:
                keep.append(o)
        else:
            keep.append(o)
    return keep


def packet_contacts(data):
    if len(data) != 181 or not data.startswith(b'#CollisionData$') or data[-2:] != b'\r\n':
        return None
    return {struct.unpack_from('<hh', data, offset) for offset in range(39, 179, 28)
            if any(data[offset:offset+28])}


class SimCurveReplay:
    def __init__(self, node, qos):
        if os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE') != 'LOCALHOST' or os.environ.get('ROS_STATIC_PEERS'):
            raise ValueError('MORAI accident replay requires localhost discovery')
        self.node = node
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # Linux supplies the actual socket arrival time, including packets queued
        # while the planner was busy or while the simulator was paused.
        self.timestamp_option = getattr(socket, 'SO_TIMESTAMPNS', 35)
        self.sock.setsockopt(socket.SOL_SOCKET, self.timestamp_option, 1)
        self.sock.bind(('127.0.0.1', 9098))
        self.sock.setblocking(False)
        self.publisher = node.create_publisher(LocalPlan, TOPIC, 1)
        self.display = node.create_publisher(Path, '/planning/local_path', 1)
        node.create_subscription(LocalPlan, '/planning/local_plan', self.on_final, qos)
        self.reset()

    def reset(self):
        self.path = self.override = None
        self.used = self.departed = self.past_accident = False
        self.contacts = set()
        self.contact_rx = self.offer_at = 0.
        self.end_reason = None
        self.hold_reason = None

    def poll(self):
        now = time.monotonic()
        hits = set()
        received = False
        while True:
            try:
                data, ancillary, _, peer = self.sock.recvmsg(2048, 128)
            except BlockingIOError:
                break
            parsed = packet_contacts(data) if peer == ('127.0.0.1', 9097) else None
            if parsed is not None:
                timestamps = [struct.unpack('@ll', value) for level, kind, value in ancillary
                              if level == socket.SOL_SOCKET and kind == self.timestamp_option]
                if not timestamps:
                    continue
                sec, nsec = timestamps[0]
                age = time.time() - (sec + nsec * 1e-9)
                if not 0. <= age < .5:
                    continue
                self.contact_rx = max(self.contact_rx, now-age)
                received = True
                hits.update(parsed)
        if received:
            if hits - self.contacts:
                self.node.get_logger().warning(f'MORAI replay contact {sorted(hits)}')
            self.contacts = hits
        return now - self.contact_rx < .5

    def emit(self, plan):
        self.publisher.publish(plan)
        display = Path()
        display.header = plan.header
        if plan.valid and not plan.blocked:
            display.poses = plan.poses
        self.display.publish(display)

    def on_final(self, plan):
        route = self.node.route
        if route is None or plan.route_header != route.header or plan.map_id != route.map_id:
            return
        if self.end_reason is not None and self.end_reason != 'native return accepted':
            if self.past_accident and self.end_reason in ('reached curve endpoint', 'curve exhausted') and self.return_ready(plan):
                self.finish('native return accepted')
            else:
                self.emit(self.node._blocked('SIM_REPLAY: ' + self.end_reason, 0.))
                return
        if self.path is not None:
            if self.past_accident and self.return_ready(plan):
                self.finish('native return accepted')
            elif self.override is not None and time.monotonic()-self.offer_at < .25:
                self.emit(self.override)
                return
            else:
                hold = self.node._blocked(self.hold_reason or 'SIM_REPLAY_WAIT_CURRENT_SCENE', 0.)
                self.emit(hold)
                return
        self.emit(plan)

    def return_ready(self, plan):
        return (plan.valid and not plan.blocked and plan.status in RETURNS
                and len(plan.poses) >= 3 and plan.target_speed_mps > 0.)

    def finish(self, reason):
        self.node.get_logger().info('MORAI accident replay ended: ' + reason)
        self.path = self.override = None
        self.used = True
        self.end_reason = reason

    def update(self, driver, pose, objects, complete):
        self.override = None
        self.hold_reason = None
        fresh_contact = self.poll()
        if self.used or self.node.route.map_id != 1:
            return
        if self.path is None:
            if (driver.phase != 'WAIT_FOR_GAP' or driver.path_reason != 'FULL_BODY_COLLISION'
                    or driver.preview is None or driver.blocker['id'] != 0x40000003
                    or abs(pose[3]) > .15 or np.linalg.norm(pose[:2]-ENTRY) > 1.
                    or not complete or not fresh_contact or self.contacts or not recorded_layout(objects)
                    or not (driver.rear_yield.audit or {}).get('admission_clear')):
                return
            if not driver.motion.validate(driver.preview, pose, other_obstacles(objects))[0]:
                return
            self.path = dict(driver.preview, terminal=True)
            self.original_lane, self.adjacent_lane = driver.line, driver.target
            self.clear_station = driver.extent()[1] + driver.base.cfg.rear
            self.node.get_logger().info('MORAI accident replay: following the displayed outbound curve')
        if self.contacts - {(1, 3)}:
            self.finish('additional simulator contact')
            return
        if not complete:
            self.hold_reason = 'SIM_REPLAY_TRAFFIC_INCOMPLETE'
            return
        if not fresh_contact:
            self.hold_reason = 'SIM_REPLAY_CONTACT_FEED_STALE'
            return
        if not recorded_layout(objects):
            self.hold_reason = 'SIM_REPLAY_LAYOUT_CHANGED'
            return
        xy = self.path['xy']
        adjacent = self.adjacent_lane.project(pose[:2])
        self.past_accident = (self.original_lane.project(pose[:2]).station > self.clear_station
                              and adjacent.distance < .4 and abs(angle_delta(pose[2], adjacent.heading)) < .15)
        gap = np.linalg.norm(xy-pose[:2], axis=1)
        if gap.min() > 1.5 or np.linalg.norm(xy[-1]-pose[:2]) < .8:
            self.finish('left curve' if gap.min() > 1.5 else 'reached curve endpoint')
            return
        progress = float(np.linalg.norm(xy[0]-pose[:2]))
        if not self.departed and progress > .35:
            self.departed = True
            driver.commit_passer()
        if not self.departed and not (driver.rear_yield.audit or {}).get('admission_clear'):
            self.hold_reason = 'SIM_REPLAY_WAIT_REAR_PASSAGE'
            return
        try:
            remaining = crop_committed(self.path, pose)
        except ValueError:
            self.finish('curve exhausted')
            return
        # Check other actors and the road at the current pose on the frozen curve.
        speed = driver.passing_speed
        if speed <= 0.:
            self.hold_reason = 'SIM_REPLAY_FOLLOW_GAP_HOLD'
            return
        if speed > driver.maneuver_speed:
            speed = min(speed, route_speed_limit(remaining['xy'], 3.6*speed, terminal=True)/3.6)
        driver.motion.following = driver.passer_follow is not None
        driver.motion.target_mps = speed
        valid, reason = driver.motion.validate(remaining, pose, other_obstacles(objects))
        if not valid:
            self.hold_reason = 'SIM_REPLAY_' + reason
            return
        self.override = self.node._pack(remaining, speed)
        self.override.status = 'MORAI_SIM_ACCIDENT_REPLAY'
        self.offer_at = time.monotonic()
        self.emit(self.override)
