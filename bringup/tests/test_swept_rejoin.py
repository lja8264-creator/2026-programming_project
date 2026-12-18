"""A diagonal join can be safe while the raw centerline still overlaps a car."""
import copy,json,math,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_core import projection


class Taper:
    def contains(self,points,yaw):
        x=points[:,:,0];upper=np.maximum(1.75,5.5-.25*np.maximum(0.,x-26.))
        return bool(((points[:,:,1]<=upper)&(points[:,:,1]>=-1.75)).all())


def scene(enabled=True):
    ref=np.c_[np.arange(0.,160.,.25),np.zeros(640)]
    core=LocalRouteSelector(ref,Taper(),InspectionConfig(),fixed_cruise_speed=True,
        prioritize_global_return=True,swept_rejoin_enabled=enabled)
    pose=np.array([18.,3.8,0.,0.]);car=dict(id=1,center=np.array([18.,0.,1.]),size=np.array([4.8,2.1,2.]),yaw=0.)
    x=np.arange(18.,23.5,.25)
    core.active=dict(xy=np.c_[x,np.full(len(x),3.8)],yaw=np.zeros(len(x)),offset=3.8,
                     end_station=float(x[-1]),global_follow=False,finite_return_prefix=True)
    core.pass_station=24.;core.mode='FOLLOW_LOCAL';core.avoidance_blockers={('track',1):copy.deepcopy(car)}
    return core,pose,[car]


def update(core,pose,objects,now,scan):
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    return result,core.update(result,pose,objects,now,scan)


def test_swept_join_is_confirmed_before_scalar_pass_gate_and_stays_world_fixed():
    core,pose,objects=scene()
    for now,scan in [(0.,1),(.2,2),(.4,3)]:result,out=update(core,pose,objects,now,scan)
    assert result['global_path_safety']['blocked'] and pose[0]<core.pass_station
    assert out['state']=='RETURN_GLOBAL' and out['path']['swept_rejoin']
    assert core.validate(out['path'],pose,core.rejoin_objects(objects))==(True,'VALIDATED')
    world=out['path']['xy'].copy()
    _,kept=update(core,pose,objects,.6,4)
    np.testing.assert_array_equal(kept['path']['xy'],world)


def test_lost_blocker_duplicate_scans_and_new_occupied_join_cannot_grant_permission():
    core,pose,objects=scene()
    for now in (0.,.2,.4,.6):result,out=update(core,pose,objects,now,1)
    assert not result['priority_global_return']['confirmed']
    # An occluded object retains its original footprint in join validation.
    assert core.rejoin_objects([])[0]['id']==1
    wall=dict(id=2,center=np.array([25.,0.,1.]),size=np.array([2.,40.,2.]),yaw=0.)
    for now,scan in [(.8,2),(1.,3),(1.2,4)]:result,out=update(core,pose,objects+[wall],now,scan)
    assert not result['swept_global_rejoin']['valid']
    if out['path'] is not None:assert core.validate(out['path'],pose,objects+[wall])[0]


def test_pending_join_reuses_one_world_curve_but_rechecks_new_occupancy():
    core,pose,objects=scene()
    first,out=update(core,pose,objects,0.,1)
    assert core.pending_return is not None and not first['priority_global_return']['confirmed']
    world=core.pending_return['xy'].copy()
    second,out=update(core,pose,objects,.2,2)
    assert second['swept_global_rejoin']['reason']=='REVALIDATED_PENDING_WORLD_JOIN'
    np.testing.assert_allclose(core.pending_return['xy'],world)
    wall=dict(id=8,center=np.array([28.,0.,1.]),size=np.array([2.,40.,2.]),yaw=0.)
    blocked,out=update(core,pose,objects+[wall],.4,3)
    assert not blocked['priority_global_return']['confirmed']
    assert core.pending_return is None and core.return_scans==0
    for now,scan in [(.6,4),(.8,5)]:result,out=update(core,pose,objects,now,scan)
    assert not result['priority_global_return']['confirmed']
    result,out=update(core,pose,objects,1.,6)
    assert result['priority_global_return']['confirmed']


def test_pending_join_does_not_weaken_callback_gap_or_duplicate_scan_gate():
    core,pose,objects=scene()
    for now,scan in [(0.,1),(.4,2),(.8,3)]:result,out=update(core,pose,objects,now,scan)
    assert result['priority_global_return']['confirmed_scans']==1
    for now in (.9,1.,1.1):result,out=update(core,pose,objects,now,3)
    assert not result['priority_global_return']['confirmed']


def test_recorded_last_obstacle_now_has_a_fully_validated_join():
    root=Path(__file__).resolve().parents[1];p=root/'verification/final_obstacle_recorded_snapshot_20261101.json'
    if not p.exists():pytest.skip('Local MORAI recording is not distributed')
    sys.path.insert(0,str(root/'tools'))
    from replay_offroad_comfort_filter import decode_json_occupancy,yaw_from_quaternion,stamp
    from morai_navigation.lattice_road import LatticeRoad
    m=json.loads(p.read_text());state=m['state'];p=state['pose']['position']
    pose=np.array([p['x'],p['y'],yaw_from_quaternion(state['pose']['orientation']),state['twist']['linear']['x']])
    objects=decode_json_occupancy(m['objects'],max(stamp(state),stamp(m['objects']))+.01)
    ref=np.array([[p['pose']['position'][k] for k in ['x','y']] for p in m['route']['poses']])
    road=LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()),m['route']['link_ids'])
    core=LocalRouteSelector(ref,road,InspectionConfig(cruise_mps=50/3.6,maximum_horizon_m=100.,horizon_time_s=8.),
        fixed_cruise_speed=True,prioritize_global_return=True,swept_rejoin_enabled=True,smooth_avoidance_enabled=True)
    old=m.get('last_valid_candidate',m['candidate']);xy=np.array([[p['pose']['position'][k] for k in ['x','y']] for p in old['poses']])
    yaw=np.array([yaw_from_quaternion(p['pose']['orientation']) for p in old['poses']])
    station,*_=projection(ref,pose);end,*_=projection(ref,[*xy[-1],yaw[-1],0.],station,forward_window=100.)
    core.active=dict(xy=xy,yaw=yaw,offset=3.9,end_station=end,global_follow=False)
    core.turn_job=SimpleNamespace(future=None,error=None)
    core.pass_station=m['selection']['return_guard_pass_station_m'];core.mode='FOLLOW_LOCAL'
    for now,scan in [(0.,1),(.2,2),(.4,3)]:result,out=update(core,pose,objects,now,scan)
    assert result['global_path_safety']['blocked']
    assert out['state']=='RETURN_GLOBAL' and out['path']['swept_rejoin']
    assert core.validate(out['path'],pose,objects)==(True,'VALIDATED')
