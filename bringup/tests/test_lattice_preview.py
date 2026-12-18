import numpy as np
import rclpy
from rclpy.serialization import serialize_message
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from visualization_msgs.msg import Marker
from morai_navigation.lattice_core import preview_candidates
from morai_navigation.lattice_planner import LatticePlanner


def test_preview_has_seven_forward_fans_in_vehicle_heading_and_never_valid():
    pose=np.array([10.,20.,np.pi/2,0.]);paths=preview_candidates(pose)
    assert len(paths)==7
    for p in paths:
        assert p['preview'] and not p['valid']
        assert np.allclose(p['xy'][0],pose[:2])
        assert abs(p['xy'][-1,1]-45.)<1e-8
        assert abs(p['xy'][-1,0]-(10-p['offset']))<1e-8


class Capture:
    def publish(self,m):serialize_message(m);self.message=m


def test_no_route_draws_preview_but_publishes_no_executable_local_path():
    rclpy.init();n=LatticePlanner()
    try:
        n.output=Capture();n.path_pub=Capture();n.markers=Capture()
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=n.get_clock().now().to_msg()
        state.child_frame_id='base_link';state.status=CmdAndPoseVel.VALID;state.map_id=1
        state.pose.position.x=10.;state.pose.position.y=20.;state.pose.position.z=.1;state.pose.orientation.w=1.
        n.on_state(state);n.tick()
        assert not n.output.message.valid and n.output.message.blocked
        assert n.output.message.poses==[] and n.path_pub.message.poses==[]
        lines=[m for m in n.markers.message.markers if m.action==Marker.ADD and m.type==Marker.LINE_STRIP]
        assert len(lines)==7 and all(m.ns=='lattice_preview' for m in lines)
        assert all(len(m.points)>90 for m in lines)
        assert all(abs(m.points[0].z-.4)<1e-8 for m in lines)
        assert any(m.type==Marker.TEXT_VIEW_FACING and 'PREVIEW ONLY' in m.text for m in n.markers.message.markers)
    finally:n.destroy_node();rclpy.shutdown()
