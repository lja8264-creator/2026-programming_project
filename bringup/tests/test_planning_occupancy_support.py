import copy
import numpy as np
from builtin_interfaces.msg import Time
from morai_common.occupancy import decode_occupancy
from morai_navigation.planning_occupancy import occupancy_message,inherit_source_metadata


def test_original_scan_support_survives_execution_serialization_and_canonical_fallback():
    support=np.array([[10.,-.8,.4],[10.2,.7,.5],[12.,.1,.6]])
    obj=dict(source_id=9,center=np.array([11.,0.,.5]),size=np.array([2.,1.5,.2]),yaw=0.,
        polygon=support[:,:2],support=support,partial=True,velocity=np.zeros(2),extra_padding=.35)
    stamp=Time(sec=1000);msg=occupancy_message([obj],stamp,'mgeo_local',1,1000.)
    assert np.array_equal([[p.x,p.y,p.z]for p in msg.objects[0].observed_points],support)
    assert msg.header.stamp==stamp and msg.objects[0].last_observed_stamp==stamp
    original=copy.deepcopy(msg);decoded,_=decode_occupancy(msg,1000.1,'mgeo_local',1)
    inherited=inherit_source_metadata(decoded,msg)
    fallback=occupancy_message(inherited,stamp,'mgeo_local',1,1000.1)
    assert fallback.objects[0].observed_points==msg.objects[0].observed_points
    assert fallback.objects[0].last_observed_stamp==stamp and msg==original
