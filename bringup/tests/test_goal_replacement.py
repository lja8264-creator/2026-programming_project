"""Regression: RViz waypoints append by default; replacement remains configurable."""
import json
from pathlib import Path

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from morai_navigation.global_planner import GlobalPlanner


@pytest.mark.parametrize('append', [False, True, None])
def test_goal_mode_and_current_start(tmp_path, append):
    nodes=[{'idx':str(i),'point':[float(i*10),0.,0.]} for i in range(4)]
    links=[{'idx':f'link{i}','from_node_idx':str(i),'to_node_idx':str(i+1),
            'points':[[float(x),0.,0.] for x in range(i*10,(i+1)*10+1)]} for i in range(3)]
    (tmp_path/'node_set.json').write_text(json.dumps(nodes))
    (tmp_path/'link_set.json').write_text(json.dumps(links))
    args=['--ros-args','-p',f'map_path:={tmp_path}','-p',f'save_path:={tmp_path}/result.json']
    if append is not None:
        args += ['-p',f'append_goals:={str(append).lower()}']
    rclpy.init(args=args)
    append = True if append is None else append
    planner=GlobalPlanner()
    def state(x):
        msg=CmdAndPoseVel();msg.header.frame_id='mgeo_local';msg.header.stamp=planner.get_clock().now().to_msg()
        msg.child_frame_id='base_link';msg.pose.position.x=x;msg.pose.orientation.w=1.
        msg.status=CmdAndPoseVel.VALID;msg.map_id=1;planner.on_state(msg)
    def goal(x):
        msg=PoseStamped();msg.header.frame_id='mgeo_local';msg.pose.position.x=x;msg.pose.orientation.w=1.
        planner.goal(msg)
    try:
        state(2.);goal(8.)
        assert len(planner.waypoints)==1
        state(4.);goal(18.)
        result=json.loads((tmp_path/'result.json').read_text())
        assert len(planner.waypoints)==(2 if append else 1)
        assert planner.points[0,0]==pytest.approx(2. if append else 4.)
        assert planner.points[-1,0]==pytest.approx(18.)
        assert result['length_m']==pytest.approx(16. if append else 14.)
        assert result['links']==['link0','link1']
        assert result['append_goals'] is append
        accepted=planner.points.copy()
        goal(10000.)
        assert np.array_equal(planner.points,accepted)
        assert json.loads((tmp_path/'result.json').read_text())==result
        planner.active=True
        goal(28.)
        assert np.array_equal(planner.points,accepted)
        assert 'Stop before' in planner.reason
    finally:
        planner.destroy_node();rclpy.shutdown()
