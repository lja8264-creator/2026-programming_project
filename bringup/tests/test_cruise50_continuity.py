"""50 km/h policy and blocked advisory lanes, without simulator commands."""
import numpy as np
import pytest
import rclpy
from morai_navigation.lattice_inspection import InspectionConfig, inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.path_tracker import PathTracker
from morai_common.safety import braking_envelope,VehicleEnvelope
from morai_vehicle_interface.vehicle_command_bridge import VehicleCommandBridge
from test_preview_latest_inputs import node


class Road:
    def contains(self, points, yaw):
        return bool((abs(points[:, :, 1]) < 8.).all())


@pytest.mark.parametrize('side', [-4., 4.])
def test_side_blocked_candidates_do_not_stop_clear_global_at_fifty(side):
    cfg=InspectionConfig(cruise_mps=50/3.6,maximum_horizon_m=100.,horizon_time_s=8.)
    reference=np.c_[np.arange(0.,220.,.25),np.zeros(880)]
    core=LocalRouteSelector(reference,Road(),cfg,fixed_cruise_speed=True)
    pose=np.array([0.,0.,0.,50/3.6])
    objects=[dict(id=1,center=np.array([25.,side,1.]),size=np.array([4.,.5,2.]),yaw=0.)]
    result=inspect_candidates(pose,objects,core.cfg,reference,reference_source='GLOBAL_PATH')
    execution=core.update(result,pose,objects,0.,1)
    assert sum(p['obstacle_blocked'] for p in result['paths'])>=2
    assert execution['state']=='FOLLOW_GLOBAL'
    assert execution['speed_mps']==pytest.approx(50/3.6)
    assert core.validate(execution['path'],pose,objects)==(True,'VALIDATED')
    assert result['global_path_safety']['evaluated_horizon_m']==pytest.approx(100.)


@pytest.mark.parametrize('cls', [PathTracker,VehicleCommandBridge])
@pytest.mark.parametrize('speed', [50.,50.1])
def test_real_node_speed_boundary_in_preview(cls,speed):
    rclpy.init(args=['--ros-args','-p',f'max_speed_kmh:={speed}',
                    '-p','drive_enabled:=false','-p','command_port:=49031'])
    instance=None
    try:
        if speed>50.:
            with pytest.raises(ValueError,match='50km/h'):cls()
        else:
            instance=cls()
            assert not (instance.drive_enabled if cls is PathTracker else instance.cfg['drive_enabled'])
    finally:
        if instance is not None:instance.destroy_node()
        rclpy.shutdown()


def test_checked_candidate_is_delivered_before_selection_diagnostics(node):
    n,*_=node
    class Selection:
        def publish(self,message):
            assert n.output.message.valid and not n.output.message.blocked
            assert len(n.output.message.poses)>3
    n.selection_pub=Selection()
    n.tick()


def test_fifty_kmh_braking_checks_observed_obstacle_beyond_legacy_45m_window():
    speed=50/3.6
    wall=dict(id=1,center=np.array([60.,0.,1.]),size=np.array([2.,20.,2.]),yaw=0.)
    result=braking_envelope([0.,0.,0.,speed],[wall],VehicleEnvelope(),speed,
                            sensor_age=.5,deceleration=2.)
    assert 45.<result['clearance_m']<60.
    assert result['speed_cap_mps']<speed
    assert result['required_stopping_m']>45.


def test_clear_global_rechecks_latest_world_once_without_validating_discarded_curves(monkeypatch):
    cfg=InspectionConfig(cruise_mps=50/3.6,maximum_horizon_m=100.,horizon_time_s=8.)
    reference=np.c_[np.arange(0.,220.,.25),np.zeros(880)]
    core=LocalRouteSelector(reference,Road(),cfg,fixed_cruise_speed=True)
    pose=np.array([0.,0.,0.,50/3.6]);calls=[];original=core.validate
    def validate(path,current,objects):
        calls.append(tuple(o['id'] for o in objects))
        return original(path,current,objects)
    monkeypatch.setattr(core,'validate',validate)
    for scan in (1,2):
        result=inspect_candidates(pose,[],core.cfg,reference,reference_source='GLOBAL_PATH')
        out=core.update(result,pose,[],scan*.1,scan)
        assert out['state']=='FOLLOW_GLOBAL'
    assert calls==[(),()]
    wall=dict(id=9,center=np.array([10.,0.,1.]),size=np.array([4.,40.,2.]),yaw=0.)
    result=inspect_candidates(pose,[wall],core.cfg,reference,reference_source='GLOBAL_PATH')
    out=core.update(result,pose,[wall],.3,3)
    assert out['path'] is None and out['speed_mps']==0.
    assert (9,) in calls
