"""Controller preview must not extrapolate steering after the follower stops."""
import numpy as np
from morai_common.safety import VehicleEnvelope
from morai_navigation.guard_speed_preview import guard_speed_preview
from morai_navigation.pursuit_geometry import PurePursuitSettings


def test_short_terminal_path_keeps_approaching_without_a_behind_target_fault():
    xy=np.c_[np.linspace(0.,5.,21),np.zeros(21)];yaw=np.zeros(21)
    objects=[dict(center=np.array([2.,10.,1.]),size=np.array([1.,1.,1.]),yaw=0.)]
    result=guard_speed_preview(xy,yaw,np.zeros(4),objects,VehicleEnvelope(),2.,.2,
        pursuit_settings=PurePursuitSettings(curvature_lookahead=True))
    assert result['speed_limit_mps']==2.
    assert all(sample['station_m']<=4.35 for sample in result['samples'])


def test_endpoint_policy_does_not_remove_a_current_forward_obstacle():
    xy=np.c_[np.linspace(0.,5.,21),np.zeros(21)];yaw=np.zeros(21)
    objects=[dict(center=np.array([4.,0.,1.]),size=np.array([1.,1.,1.]),yaw=0.)]
    result=guard_speed_preview(xy,yaw,np.zeros(4),objects,VehicleEnvelope(),2.,.2,
        pursuit_settings=PurePursuitSettings(curvature_lookahead=True))
    assert result['speed_limit_mps']==0.


def test_exhausted_path_is_left_to_the_existing_follower_stop_policy():
    xy=np.c_[np.linspace(0.,.5,4),np.zeros(4)];yaw=np.zeros(4)
    result=guard_speed_preview(xy,yaw,[.5,0.,0.,0.],[],VehicleEnvelope(),.2,.2,
        pursuit_settings=PurePursuitSettings(curvature_lookahead=True))
    assert result['samples']==[] and result['live_guardian_required']
