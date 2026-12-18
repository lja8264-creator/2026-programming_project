"""Recorded return join: retain local curvature policy before a later global bend."""
import copy,json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from morai_common.occupancy import decode_occupancy,stamp_seconds
from morai_navigation.lattice_core import projection,vehicle_samples
from morai_navigation.lattice_geometry import frenet_curve
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.turn_connector import bounded_curvature

ROOT=Path(__file__).resolve().parents[1]


def attrs(value):
    if isinstance(value,dict):return SimpleNamespace(**{k:attrs(v) for k,v in value.items()})
    if isinstance(value,list):return [attrs(v) for v in value]
    return value


@pytest.fixture(scope='module')
def recorded():
    capture=ROOT/'verification/clear_latch_recovery_result.json'
    if not capture.exists():pytest.skip('Recorded recovery snapshot is unavailable')
    m=json.loads(capture.read_text())['last_messages']
    pose=np.array(m['decision']['classification_inputs']['pose_m_rad_mps'])
    reference=np.array([[p['pose']['position'][k] for k in ('x','y')] for p in m['route']['poses']])
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),m['route']['link_ids'])
    message=attrs(m['objects']);objects,scan_key=decode_occupancy(message,stamp_seconds(message.header.stamp),'mgeo_local',1)
    assert scan_key==(message.header.stamp.sec,message.header.stamp.nanosec)
    station,lateral,heading,arc=projection(reference,pose)
    return SimpleNamespace(pose=pose,reference=reference,cfg=cfg,road=road,objects=objects,station=station)


def scene(s,cfg=None):
    cfg=cfg or s.cfg
    selector=LocalRouteSelector(s.reference,s.road,cfg,fixed_cruise_speed=True)
    selector.pass_station=s.station-1.;selector.mode='RETURN_GLOBAL'
    result=inspect_candidates(s.pose,s.objects,cfg,s.reference,reference_source='GLOBAL_PATH')
    return selector,result


def test_recorded_global_tail_does_not_invalidate_checked_local_zero_offset_join(recorded):
    s=recorded;selector,result=scene(s);center=result['paths'][3]
    assert not center['obstacle_blocked']
    assert selector.validate(dict(xy=center['xy'],yaw=center['yaw'],global_follow=False),s.pose,s.objects)==(False,'STEERING_LIMIT')
    prefix=selector.finite_return_prefix(result,s.pose,s.objects)
    assert prefix is not None and prefix['window_limited'] and prefix['finite_return_prefix']
    assert not prefix['global_follow'] and 33.<prefix['end_station']-s.station<34.
    assert selector.validate(prefix,s.pose,s.objects)==(True,'VALIDATED')
    assert np.min(s.road.clearance(vehicle_samples(prefix['xy'],prefix['yaw'],s.cfg),prefix['yaw']))>0.
    # This construction joins zero offset exactly at16m, well before its
    # finite endpoint. No lateral-offset portion is silently cut off.
    ref=result['reference'];slope=np.tan(s.pose[2]-ref['heading'])*(1-np.gradient(ref['yaw'],ref['samples'])[0]*ref['lateral'])
    raw=frenet_curve(ref['samples'],ref['xy'],ref['yaw'],ref['lateral'],slope,0.,s.cfg.transition)
    after=ref['samples']>=s.cfg.transition
    np.testing.assert_allclose(raw[after],ref['xy'][after],atol=1e-10,rtol=0.)
    for i in range(len(prefix['xy'])-2):
        assert bounded_curvature(prefix['xy'][i:],prefix['yaw'][i:],s.cfg.max_curvature)


def test_full_selector_returns_finite_nonterminal_blue_and_existing_speed_bound(recorded):
    s=recorded;selector,result=scene(s)
    output=selector.update(result,s.pose,s.objects,0.,1)
    assert output['state']=='RETURN_GLOBAL' and output['path']['finite_return_prefix']
    assert result['paths'][3]['state']=='BLUE' and not output['terminal']
    assert output['speed_mps']==pytest.approx(30/3.6)
    assert output['speed_mps']<=selector.finite_prefix_speed(output['path'],s.pose,30/3.6)
    # An attempted extension encounters the same far-tail limit. The old
    # checked finite geometry remains usable, including without an async job.
    held=selector.committed(s.pose,s.objects,s.station,35.)
    assert held is not None and held['window_limited']
    assert selector.validate(held,s.pose,s.objects)==(True,'VALIDATED')
    endpose=np.r_[held['xy'][-1],held['yaw'][-1],0.]
    assert selector.finite_prefix_speed(held,endpose,30/3.6)==0.


@pytest.mark.parametrize('change',['no_blocker','not_passed','blocked_tail','nonzero_target','modified_curve','future_physical_limit'])
def test_fallback_is_restricted_to_original_passed_zero_offset_local_join(recorded,change):
    s=recorded;selector,result=scene(s);center=result['paths'][3]
    if change=='no_blocker':selector.pass_station=None
    elif change=='not_passed':selector.pass_station=s.station+1.
    elif change=='blocked_tail':center['obstacle_blocked']=True
    elif change=='nonzero_target':center['offset_m']=1.3
    elif change=='modified_curve':center['xy'][40,0]+=.001
    elif change=='future_physical_limit':center['yaw'][-2]+=.2
    assert selector.finite_return_prefix(result,s.pose,s.objects) is None


def test_unsafe_entry_turn_cannot_be_hidden_by_cropping(recorded):
    s=recorded;selector,result=scene(s,replace(s.cfg,transition=4.))
    assert selector.finite_return_prefix(result,s.pose,s.objects) is None


def test_current_intrusion_and_entry_mismatch_remain_blocking(recorded):
    s=recorded;selector,result=scene(s);prefix=selector.finite_return_prefix(result,s.pose,s.objects)
    assert prefix is not None
    object=dict(id=999,center=np.r_[prefix['xy'][30],0.],size=np.array([1.,1.,1.]),yaw=0.,extra_padding=0.)
    assert selector.finite_return_prefix(result,s.pose,s.objects+[object]) is None
    displaced=s.pose.copy();displaced[0]+=1.
    assert selector.finite_return_prefix(result,displaced,s.objects) is None


def test_latest_tail_intrusion_cannot_hide_behind_clear_display_flag(recorded):
    from morai_common.collision import collides
    s=recorded;selector,result=scene(s);center=result['paths'][3]
    prefix=selector.finite_return_prefix(result,s.pose,s.objects)
    direction=np.array([np.cos(center['yaw'][-1]),np.sin(center['yaw'][-1])])
    normal=np.array([-direction[1],direction[0]])
    point=center['xy'][-1]+2.*direction-1.5*normal
    intrusion=dict(id=1001,center=np.r_[point,0.],size=np.array([.2,.2,1.]),yaw=0.,extra_padding=0.)
    latest=s.objects+[intrusion]
    assert not center['obstacle_blocked']  # deliberately older display evidence
    assert not collides(prefix['xy'],prefix['yaw'],[intrusion],selector.cfg)
    assert selector.validate(dict(xy=center['xy'],yaw=center['yaw'],global_follow=True),s.pose,latest)==(False,'FULL_BODY_COLLISION')
    assert selector.finite_return_prefix(result,s.pose,latest) is None


def test_prediction_into_future_tail_cannot_be_cropped(recorded):
    from morai_common.collision import collides,trajectory_collides
    from morai_common.safety import arrival_times
    s=recorded;selector,result=scene(s);center=result['paths'][3]
    prefix=selector.finite_return_prefix(result,s.pose,s.objects)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(center['xy'],axis=0),axis=1))]
    target=np.sqrt(1.5/np.max(np.abs(np.gradient(center['yaw'],arc))))
    times=arrival_times(arc,abs(s.pose[3]),target)+.25
    velocity=np.array([3.,0.])
    crossing=dict(id=1002,center=np.r_[center['xy'][-1]-times[-1]*velocity,0.],
        size=np.array([.2,.2,1.]),yaw=0.,extra_padding=0.,velocity=np.r_[velocity,0.])
    latest=s.objects+[crossing]
    assert not center['obstacle_blocked']
    assert not collides(center['xy'],center['yaw'],[crossing],selector.cfg)
    assert not trajectory_collides(prefix['xy'],prefix['yaw'],[crossing],selector.cfg,s.pose[3])
    assert trajectory_collides(center['xy'],center['yaw'],[crossing],selector.cfg,s.pose[3])
    assert selector.validate(dict(xy=center['xy'],yaw=center['yaw'],global_follow=True),s.pose,latest)==(False,'FULL_BODY_COLLISION')
    assert selector.finite_return_prefix(result,s.pose,latest) is None
