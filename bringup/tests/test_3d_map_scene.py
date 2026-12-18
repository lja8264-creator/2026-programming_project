"""3D map geometry and oriented obstacle placement regression checks."""
import math
import numpy as np
import pytest
from geometry_msgs.msg import TransformStamped
from morai_navigation.road_geometry import road_ribbon
from morai_lidar_perception.map_obstacle_view import global_box


def test_road_ribbon_preserves_height_and_width():
    surface=road_ribbon([[0.,0.,1.],[10.,0.,2.]],4.,4.)
    assert surface.shape==(6,3)
    assert set(surface[:,1])=={-2.,2.}
    assert surface[:,2].min()==pytest.approx(.96)
    assert surface[:,2].max()==pytest.approx(1.96)
    a,b,c=surface[:3]
    assert np.cross(b-a,c-a)[2]>0


def test_global_obstacle_is_rotated_not_axis_aligned():
    transform=TransformStamped();t=transform.transform.translation;q=transform.transform.rotation
    t.x,t.y,t.z=100.,200.,3.;q.z=q.w=math.sqrt(.5)
    center,size,orientation=global_box([2.,0.,1.],[1.,2.,3.],transform)
    assert center==pytest.approx([100.,202.,4.])
    assert size==pytest.approx([1.,2.,3.])
    assert orientation==pytest.approx([0.,0.,math.sqrt(.5),math.sqrt(.5)])


def test_invalid_box_rejected():
    transform=TransformStamped();transform.transform.rotation.w=1.
    with pytest.raises(ValueError):global_box([float('nan'),0,0],[1,1,1],transform)
    with pytest.raises(ValueError):global_box([0,0,0],[-1,1,1],transform)
