"""An exact geometry cache must never cache freshness, TF or caller mutations."""
import copy
import numpy as np
import pytest
import rclpy
from builtin_interfaces.msg import Time
from geometry_msgs.msg import Point,Vector3
from nav_msgs.msg import Odometry
from vehicle_state_interface_msgs.msg import LidarObstacles,LidarObstacle
import morai_navigation.scan_obstacle_buffer as module


@pytest.fixture
def scan():
    rclpy.init();buffer=module.ScanObstacleBuffer(cache_geometry=True)
    for ns in [0,100000000]:
        pose=Odometry();pose.header.frame_id='mgeo_local';pose.child_frame_id='base_link';pose.header.stamp=Time(sec=10,nanosec=ns)
        pose.pose.pose.orientation.w=1.;pose.pose.pose.position.x=3.;buffer.add_pose(pose)
    msg=LidarObstacles();msg.header.frame_id='base_link';msg.header.stamp=Time(sec=10,nanosec=50000000);msg.valid=True
    item=LidarObstacle();item.id=7;item.center=Point(x=10.,y=0.,z=1.);item.size=Vector3(x=2.,y=2.,z=2.);item.orientation.w=1.
    item.support_points=[Point(x=x,y=y,z=z) for x,y,z in [(9.,-1.,0.),(11.,-1.,0.),(11.,1.,2.),(9.,1.,2.)]]
    msg.objects=[item]
    try:yield buffer,msg
    finally:rclpy.shutdown()


def test_same_complete_message_and_transform_avoids_rebuilding_geometry(scan,monkeypatch):
    buffer,msg=scan;calls=[];original=module.observed_footprint
    monkeypatch.setattr(module,'observed_footprint',lambda *a:(calls.append(1) or original(*a)))
    first=buffer.decode(msg,10.1);second=buffer.decode(copy.deepcopy(msg),10.2)
    assert len(calls)==1 and buffer.cache_hits==1
    for key in first[0]:np.testing.assert_array_equal(first[0][key],second[0][key])
    first[0]['support'][:]=999.;second[0]['center'][:]=999.
    third=buffer.decode(msg,10.2)
    assert np.max(third[0]['support'])<999. and third[0]['center'][0]!=999.
    msg.objects[0].support_points[0].x-=.2
    changed=buffer.decode(msg,10.2)
    assert len(calls)==2 and not np.array_equal(third[0]['support'],changed[0]['support'])


@pytest.mark.parametrize('fault',['old','invalid','frame','geometry','gap','cleared_tf'])
def test_cache_never_hides_invalid_stale_or_untransformable_input(scan,fault):
    buffer,msg=scan;buffer.decode(msg,10.1);now=10.2
    if fault=='old':now=10.7
    if fault=='invalid':msg.valid=False
    if fault=='frame':msg.header.frame_id='other'
    if fault=='geometry':msg.objects[0].center.x=float('nan')
    if fault=='gap':buffer.gaps=[(10.,10.1)]
    if fault=='cleared_tf':buffer.clear()
    with pytest.raises(Exception):buffer.decode(msg,now)
