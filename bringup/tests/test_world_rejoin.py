"""Recorded offset return at a route kink, including restart and intrusion."""
import json
import math
from pathlib import Path
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from morai_navigation.lattice_core import projection
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.world_rejoin import world_rejoin_candidates


ROOT=Path(__file__).resolve().parents[1]


def scene():
    data=json.loads((ROOT/'tests/fixtures/return_at_route_kink.json').read_text())
    reference=np.array(data['reference']);pose=np.array(data['pose'])
    objects=[{k:np.array(v) if k in ('center','size','polygon','velocity') else v
              for k,v in o.items()} for o in data['objects']]
    cfg=InspectionConfig(transition=13.,cruise_mps=50/3.6,maximum_horizon_m=100.,horizon_time_s=8.)
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),data['link_ids'])
    core=LocalRouteSelector(reference,road,cfg,fixed_cruise_speed=True,
        prioritize_global_return=True,smooth_avoidance_enabled=True,swept_rejoin_enabled=True,
        continuous_return_enabled=True,immediate_safe_return_enabled=True)
    result=inspect_candidates(pose,objects,cfg,reference,reference_source='GLOBAL_PATH')
    return core,result,pose,objects,data


@pytest.mark.parametrize('restarted',[False,True])
def test_kink_has_a_checked_return_instead_of_exhausting_the_old_window(restarted):
    core,result,pose,objects,data=scene();center=result['paths'][3]
    assert core.validate(dict(xy=center['xy'],yaw=center['yaw'],global_follow=False),pose,objects)==(False,'STEERING_LIMIT')
    if not restarted:
        core.pass_station=data['pass_station']
        # The old finite offset geometry has already reached its braking end.
        core.active=dict(xy=center['xy'][:4],yaw=center['yaw'][:4],offset=-2.6,
            end_station=result['reference']['station']+.5,global_follow=False,window_limited=True)
    output=core.update(result,pose,objects,0.,1)
    assert output['state']=='RETURN_GLOBAL' and output['speed_mps']>1.
    assert output['path']['world_rejoin'] and output['path']['swept_rejoin']
    assert core.validate(output['path'],pose,objects)==(True,'VALIDATED')
    np.testing.assert_allclose(output['path']['xy'][0],pose[:2],atol=1e-9)
    # Reuse the checked world geometry instead of moving the merge ahead.
    end=output['path']['rejoin_end_station']
    next_result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    kept=core.update(next_result,pose,objects,.2,2)
    assert kept['path']['world_rejoin'] and kept['path']['rejoin_end_station']==end
    assert core.validate(kept['path'],pose,objects)[0]


def test_new_or_remembered_obstacle_still_blocks_a_world_join():
    core,result,pose,objects,data=scene()
    path=core.update(result,pose,objects,0.,1)['path']
    point=path['xy'][25]
    intrusion=dict(id=900,center=np.r_[point,1.],size=np.array([1.,1.,1.]),yaw=0.)
    assert core.validate(path,pose,objects+[intrusion])==(False,'FULL_BODY_COLLISION')
    core.avoidance_blockers={('track',900):intrusion}
    assert not core.validate(path,pose,core.rejoin_objects(objects))[0]


def test_road_and_local_curvature_limits_are_not_relaxed():
    core,result,pose,objects,data=scene()
    proposals=list(world_rejoin_candidates(CubicSpline(core.arc,core.reference,axis=0),result['reference'],pose,core.cfg))
    assert len(proposals)<=27
    assert any(core.validate(p,pose,objects)==(False,'OUTSIDE_MAPPED_ROAD') for p in proposals)
    assert any(core.validate(p,pose,objects)==(False,'STEERING_LIMIT') for p in proposals)
    core.road=None
    assert all(not core.validate(p,pose,objects)[0] for p in proposals)


def test_invalid_inputs_never_authorize_rejoin():
    core,result,pose,objects,data=scene();result['input_valid']=False
    output=core.update(result,pose,objects,0.,1)
    assert output['path'] is None and output['speed_mps']==0.


@pytest.mark.parametrize('fast',[False,True])
@pytest.mark.parametrize('return_only',[False,True])
def test_recorded_return_can_be_followed_without_a_window_end_stop_or_road_exit(fast,return_only):
    from morai_common.collision import collides
    from morai_navigation.follower_core import Follower
    from morai_navigation.lattice_core import vehicle_samples
    from morai_navigation.speed_profile import local_speed_limit
    core,result,pose,objects,data=scene()
    core.cfg.fast_global_return_enabled=fast
    core.cfg.polyline_local_paths=return_only
    core.cfg.return_full_body_checks=return_only
    path=core.update(result,pose,objects,0.,1)['path']
    follower=Follower(np.c_[path['xy'],np.zeros((len(path['xy']),2))],50.,sign=1.,
        curvature_lookahead=True,turn_preview_angle=.35,minimum_lookahead=1.5,
        steering_rate_per_second=2.,lookahead_time_s=.55,maximum_lookahead_m=12.,
        minimum_lookahead_time_s=1.2,terminal=False)
    follower.steer=.012742045232666041
    ego=pose.copy();ego[3]=0.;rejoined=False
    for i in range(240):
        desired,steer,stop=follower.command(ego,0,.05,1000.+i*.05)
        assert not stop,follower.reason
        index=max(0,int(np.argmin(np.linalg.norm(path['xy']-ego[:2],axis=1)))-1)
        cap=local_speed_limit(path['xy'][index:],50.,deceleration=1.,front_buffer=core.cfg.front)/3.6
        ego[3]+=np.clip(min(desired/3.6,cap)-ego[3],-.05,.05)
        distance=ego[3]*.05;curvature=math.tan(steer*math.radians(36.25))/2.7
        middle=ego[2]+curvature*distance/2
        ego[:2]+=distance*np.array([math.cos(middle),math.sin(middle)])
        ego[2]+=curvature*distance
        assert core.road.contains(vehicle_samples(ego[None,:2],ego[None,2],core.cfg,0.),ego[None,2])
        assert not collides(ego[None,:2],ego[None,2],objects,core.cfg)
        station,lateral,_,_=projection(core.reference,ego,result['reference']['station'],forward_window=100.)
        if station>=path['rejoin_end_station']+3 and abs(lateral)<.25:
            rejoined=True;break
    assert rejoined and ego[3]>1.
