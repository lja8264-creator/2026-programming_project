"""Safety occupancy is delivered on input arrival, with original time/velocity."""
import copy
import numpy as np
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Point,Vector3
from vehicle_state_interface_msgs.msg import TrackedObstacles,TrackedObstacle
from morai_common.occupancy import decode_occupancy,stamp_seconds
from test_execution_obstacle_bridge_cache import bridge,shifted


def test_raw_arrival_publishes_before_the_next_timer_and_timer_does_not_duplicate(bridge):
    node,output,calls=bridge;node.immediate_updates=True
    raw=copy.deepcopy(node.raw);node.on_raw(raw)
    assert len(output)==1 and output[-1].valid and len(calls)==1
    assert output[-1].header.stamp==raw.header.stamp
    node.tick();assert len(output)==1 and len(calls)==1
    old=copy.deepcopy(raw);old.header.stamp=shifted(raw.header.stamp,-.01)
    node.on_raw(old);assert node.raw is raw and len(output)==1


def test_new_invalid_input_clears_immediately_and_never_hides_behind_cached_scan(bridge):
    node,output,_=bridge;node.immediate_updates=True;node.on_raw(copy.deepcopy(node.raw))
    bad=copy.deepcopy(node.raw);bad.header.stamp=shifted(bad.header.stamp,.001)
    bad.valid=False;bad.status='SENSOR_FAILED';node.on_raw(bad)
    assert not output[-1].valid and 'SENSOR_FAILED' in output[-1].status
    assert node.last_key is None


def test_waiting_raw_transform_is_retried_when_pose_arrives_not_next_timer(bridge):
    node,output,_=bridge;node.immediate_updates=True;node.scan_buffer.clear()
    raw=copy.deepcopy(node.raw);node.on_raw(raw);assert not output[-1].valid
    for delta in (-.05,.05):
        pose=Odometry();pose.header.frame_id='mgeo_local';pose.child_frame_id='base_link'
        pose.header.stamp=shifted(raw.header.stamp,delta);pose.pose.pose.orientation.w=1.;node.on_pose(pose)
    assert output[-1].valid and output[-1].header.stamp==raw.header.stamp
    assert not node.raw_pending


def test_verified_moving_canonical_fallback_preserves_motion_and_advances_at_consumer_time(bridge):
    node,output,_=bridge;node.immediate_updates=True;node.raw=None
    msg=TrackedObstacles();msg.header.frame_id='mgeo_local';msg.header.stamp=node.state.header.stamp
    msg.map_id=1;msg.valid=True
    item=TrackedObstacle();item.id=8;item.source_id=8;item.pose.position=Point(x=10.,z=1.)
    item.pose.orientation.w=1.;item.size=Vector3(x=2.,y=1.,z=2.);item.velocity.x=1.25
    item.motion_verified=True;item.last_observed_stamp=msg.header.stamp;item.velocity_uncertainty_mps=.2
    item.occupied_footprint=[Point(x=x,y=y)for x,y in [(9.,-.5),(11.,-.5),(11.,.5),(9.,.5)]]
    msg.objects=[item];node.on_obstacles(msg)
    assert output[-1].valid and output[-1].header.stamp==msg.header.stamp
    assert output[-1].objects[0].motion_verified and output[-1].objects[0].velocity.x==1.25
    decoded,_=decode_occupancy(output[-1],stamp_seconds(msg.header.stamp)+.3,'mgeo_local',1,.5)
    # Epoch-second float subtraction has sub-microsecond rounding; the source
    # nanosecond header above must remain exact, motion agrees within 1um.
    np.testing.assert_allclose(decoded[0]['center'][0],10.+1.25*.3,rtol=0.,atol=1e-6)
    assert decoded[0]['velocity_uncertainty']==.2
    assert node.count_publishers('/vehicle/control_cmd')==0
