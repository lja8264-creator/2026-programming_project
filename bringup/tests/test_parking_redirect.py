"""Destination change while driving (/mgeo/redirect_goal): planner replans from the pose, tracker keeps the mission."""
import json

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, RoutePlan
from morai_navigation.global_planner import GlobalPlanner
from morai_navigation.path_tracker import PathTracker


def _map(tmp_path):
    nodes = [{'idx': str(i), 'point': [float(i * 10), 0., 0.]} for i in range(5)]
    links = [{'idx': f'link{i}', 'from_node_idx': str(i), 'to_node_idx': str(i + 1),
              'points': [[float(x), 0., 0.] for x in range(i * 10, (i + 1) * 10 + 1)]} for i in range(4)]
    (tmp_path / 'node_set.json').write_text(json.dumps(nodes))
    (tmp_path / 'link_set.json').write_text(json.dumps(links))


def test_planner_redirect_while_driving(tmp_path):
    _map(tmp_path)
    rclpy.init(args=['--ros-args', '-p', f'map_path:={tmp_path}', '-p', f'save_path:={tmp_path}/result.json'])
    planner = GlobalPlanner()
    sent = []
    planner.redirect_pub.publish = lambda m: sent.append(('notice', json.loads(m.data)))
    planner.route_pub.publish = lambda m: sent.append(('route', [m.header.stamp.sec, m.header.stamp.nanosec], list(m.link_ids)))
    try:
        def state(x, v):
            msg = CmdAndPoseVel(); msg.header.frame_id = 'mgeo_local'; msg.header.stamp = planner.get_clock().now().to_msg()
            msg.pose.position.x = x; msg.pose.orientation.w = 1.; msg.twist.linear.x = v
            msg.status = CmdAndPoseVel.VALID; msg.map_id = 1; planner.on_state(msg)
        def goal(x):
            msg = PoseStamped(); msg.header.frame_id = 'mgeo_local'; msg.pose.position.x = x; msg.pose.orientation.w = 1.
            return msg
        state(2., 0.); planner.goal(goal(18.))
        planner.active = True; planner.started = True
        state(6., 8.)
        planner.goal(goal(35.))                      # RViz goal while driving: still refused
        assert 'Stop before' in planner.reason and planner.points[-1, 0] == pytest.approx(18.)
        sent.clear()
        planner.redirect(goal(35.))                  # redirect while driving: accepted from the current pose
        assert planner.points[0, 0] == pytest.approx(6.) and planner.points[-1, 0] == pytest.approx(35.)
        assert planner.waypoints == [[35., 0., 0.]] and 'redirected while driving' in planner.reason
        kinds = [k[0] for k in sent]
        assert kinds == ['notice', 'route']           # notice first, naming the route that follows
        assert sent[0][1]['route_stamp'] == sent[1][1] and sent[1][2] == ['link0', 'link1', 'link2', 'link3']
        assert json.loads((tmp_path / 'result.json').read_text())['redirect'] is True
        bad = goal(35.); bad.header.frame_id = 'map'; sent.clear()
        planner.redirect(bad)
        assert sent == [] and 'Redirect rejected' in planner.reason
    finally:
        planner.destroy_node(); rclpy.shutdown()


def _tracker():
    rclpy.init(args=['--ros-args', '-p', 'drive_enabled:=true', '-p', 'auto_start:=false', '-p', 'lattice_enabled:=true'])
    node = PathTracker()
    state = CmdAndPoseVel(); state.header.frame_id = 'mgeo_local'; state.header.stamp = node.get_clock().now().to_msg()
    state.child_frame_id = 'base_link'; state.status = CmdAndPoseVel.VALID; state.map_id = 1; state.pose.orientation.w = 1.
    node.on_state(state)
    return node


def _route(node, sec_offset=0):
    route = RoutePlan(); route.header.frame_id = 'mgeo_local'; route.header.stamp = node.get_clock().now().to_msg()
    route.header.stamp.sec += sec_offset; route.map_id = 1
    for x in range(11):
        p = PoseStamped(); p.pose.position.x = float(x); p.pose.orientation.w = 1.; route.poses.append(p)
    return route


def _notice(route):
    return String(data=json.dumps({'route_stamp': [route.header.stamp.sec, route.header.stamp.nanosec]}))


@pytest.mark.parametrize('order', ['notice_first', 'route_first'])
def test_tracker_continues_announced_route(order):
    node = _tracker()
    try:
        node.on_route(_route(node)); node.started = True        # mission running
        r = _route(node, 1)
        if order == 'notice_first': node.on_redirect(_notice(r)); node.on_route(r)
        else: node.on_route(r); assert not node.started; node.on_redirect(_notice(r))
        # no local plan yet: the automatic-start path keeps retrying, the mission stays started
        assert node.started and node.auto_pending_until > 0 and node.route is r
    finally:
        node.destroy_node(); rclpy.shutdown()


def test_tracker_unannounced_or_idle_route_does_not_start():
    node = _tracker()
    try:
        node.on_route(_route(node)); node.started = True
        node.on_route(_route(node, 1))                            # ordinary new route ends the mission as before
        assert not node.started and not node.auto_pending_until
        r = _route(node, 2); node.on_redirect(_notice(r)); node.on_route(r)   # announced, but nothing was running
        assert not node.started and not node.auto_pending_until
        stale = _route(node, 3); node.on_redirect(_notice(stale))           # notice for a route never received
        assert not node.started
    finally:
        node.destroy_node(); rclpy.shutdown()


def test_planner_extend_keeps_user_route_while_driving(tmp_path):
    """Parking sign with a user route that ends at the lot: the lot node is added after the user's goal."""
    _map(tmp_path)
    rclpy.init(args=['--ros-args', '-p', f'map_path:={tmp_path}', '-p', f'save_path:={tmp_path}/result.json',
                     '-p', 'append_goals:=true'])
    planner = GlobalPlanner()
    sent = []
    planner.redirect_pub.publish = lambda m: sent.append(('notice', json.loads(m.data)))
    planner.route_pub.publish = lambda m: sent.append(('route', [m.header.stamp.sec, m.header.stamp.nanosec], list(m.link_ids)))
    try:
        def state(x, v):
            msg = CmdAndPoseVel(); msg.header.frame_id = 'mgeo_local'; msg.header.stamp = planner.get_clock().now().to_msg()
            msg.pose.position.x = x; msg.pose.orientation.w = 1.; msg.twist.linear.x = v
            msg.status = CmdAndPoseVel.VALID; msg.map_id = 1; planner.on_state(msg)
        def goal(x):
            msg = PoseStamped(); msg.header.frame_id = 'mgeo_local'; msg.pose.position.x = x; msg.pose.orientation.w = 1.
            return msg
        state(2., 0.); planner.goal(goal(18.)); planner.goal(goal(25.))   # the user's two goal clicks
        user_points = planner.points.copy()
        planner.active = True; planner.started = True
        for x in (5., 8., 11., 14., 17., 20.): state(x, 8.)        # driving along the user's route
        sent.clear()
        planner.extend(goal(35.))
        assert planner.waypoints[:2] == [[18., 0., 0.], [25., 0., 0.]] and planner.waypoints[-1][0] == pytest.approx(35.)
        # the user's route is kept unchanged from 10 m behind the car up to its end, then continues to 35
        kept = planner.points[planner.points[:, 0] <= 25.]
        assert kept[0, 0] == pytest.approx(10., abs=1.) and np.allclose(kept, user_points[user_points[:, 0] >= kept[0, 0] - 1e-9])
        assert planner.points[-1, 0] == pytest.approx(35.) and 'user route extended while driving' in planner.reason
        assert [k[0] for k in sent] == ['notice', 'route'] and sent[0][1]['route_stamp'] == sent[1][1]
        assert json.loads((tmp_path / 'result.json').read_text())['extended'] is True
        planner.points = None; planner.waypoints = []; sent.clear()
        planner.extend(goal(35.))
        assert sent == [] and 'Extend rejected' in planner.reason
    finally:
        planner.destroy_node(); rclpy.shutdown()
