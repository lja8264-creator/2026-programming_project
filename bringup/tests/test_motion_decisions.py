import json
from pathlib import Path
import numpy as np
from morai_navigation.lattice_core import driving_plan,LatticeConfig,collides,route_hazard
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.decision_diagnostics import decision_status
from morai_navigation.planner_core import Planner
from test_lattice_planner import rows,reference,obstacle


def test_reuse_previous_local_curve_only_after_fresh_full_validation():
    road=LatticeRoad(rows(),['a']);pose=np.array([5.,0.,0.,0.]);obs=[obstacle(x=25.)]
    first=driving_plan(reference(),pose,obs,road)
    assert not first['blocked'];old=first['selected']
    # Sampling failed to propose the already usable lateral target this cycle.
    cfg=LatticeConfig(offsets=(0.,),lateral_refinement=False)
    held=driving_plan(reference(),pose,obs,road,cfg,previous_offset=old['offset'],previous_path=old,avoiding=True)
    assert not held['blocked'] and (held['selected'].get('continued_validated') or held['selected'].get('committed_hold'))
    assert not collides(held['selected']['xy'],held['selected']['yaw'],obs,cfg)
    # A previous success is never permission to cross a newly observed wall.
    blocked=driving_plan(reference(),pose,[obstacle(width=20.)],road,cfg,previous_offset=old['offset'],previous_path=old,avoiding=True)
    assert blocked['blocked']


def test_side_object_is_not_an_avoidance_request_and_geometry_is_not_an_obstacle():
    pose=np.array([5.,0.,0.,0.])
    assert not route_hazard(reference(),pose,[obstacle(y=-8.)])
    assert route_hazard(reference(),pose,[obstacle()])
    p=[{'valid':False,'reason':'road boundary','obstacle_blocked':False} for _ in range(7)]
    diagnostic=decision_status('BLOCKED: road boundary (7)',True,True,p)
    assert diagnostic['scene']=='STOP_PLAN_GEOMETRY'
    assert diagnostic['candidate_counts']=={'geometry':7}


def test_off_center_pose_uses_a_real_reentry_curve_instead_of_unreachable_follow_line():
    pose=np.array([5.,1.,0.,0.]);road=LatticeRoad(rows(),['a'])
    r=driving_plan(reference(),pose,[],road,LatticeConfig(target_limit=.75))
    assert not r['blocked'] and r['selected']['alignment_recovery']
    assert np.allclose(r['selected']['xy'][0],pose[:2])
    assert abs(r['selected']['xy'][-1,1])<=.75


def test_recorded_global_route_avoids_unnecessary_lane_ping_pong():
    path=Path(__file__).resolve().parents[1]/'src/morai_navigation/maps/katri/link_set.json'
    p=Planner(path);start=[16.361033159350548,1104.4580884790087,1.0631473775373217]
    goal=[143.8351179962082,1538.0544339765524,1.5730783367672678]
    original,_=p.route(start,goal);raw_changes=list(p.last_lane_changes)
    preferred,ids=p.route(start,goal,lane_change_penalty_m=30./3.6*2.)
    assert len(p.last_lane_changes)<len(raw_changes)
    assert len(p.last_lane_changes)==0
    assert np.linalg.norm(np.diff(preferred,axis=0),axis=1).sum()<np.linalg.norm(np.diff(original,axis=0),axis=1).sum()+10.
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(preferred,axis=0),axis=1))]
    yaw=np.unwrap(np.arctan2(np.gradient(preferred[:,1]),np.gradient(preferred[:,0])))
    assert np.max(np.abs(np.gradient(yaw,arc)))<=LatticeConfig().max_curvature
    from morai_navigation.lattice_core import vehicle_samples
    assert LatticeRoad(json.loads(path.read_text()),ids).contains(
        vehicle_samples(preferred,yaw,LatticeConfig(),0.),yaw)


def test_global_steering_limit_is_separate_from_lattice_comfort_limit():
    from morai_navigation.speed_profile import local_speed_limit
    def curve(radius):
        t=np.linspace(0.,2.,151);ref=np.column_stack([radius*np.sin(t),radius*(1.-np.cos(t))])
        t=np.linspace(-1.,3.5,301)
        points=np.column_stack([radius*np.sin(t),radius*(1.-np.cos(t)),np.zeros(len(t))])
        return ref,LatticeRoad([{'idx':'a','points':points.tolist(),'width_start':9.,'width_end':9.}],['a'])
    cfg=LatticeConfig();ref,road=curve(6.)
    result=driving_plan(ref,[0.,0.,0.,0.],[],road,cfg)
    assert cfg.max_curvature==.13 and cfg.route_curvature_limit>.27
    assert not result['blocked'] and 5.<local_speed_limit(result['selected']['xy'],30,True)<15.
    tighter,tight_road=curve(3.)
    assert driving_plan(tighter,[0.,0.,0.,0.],[],tight_road,cfg)['blocked']
    assert driving_plan(ref,[0.,0.,0.,0.],[],road,LatticeConfig(max_steer_deg=20.))['blocked']


def test_side_preview_collision_is_red_evidence_without_stopping_clear_global_route():
    road=LatticeRoad(rows(),['a']);pose=np.array([5.,0.,0.,0.])
    result=driving_plan(reference(),pose,[obstacle(x=25.,y=3.5)],road)
    assert not result['blocked'] and not result['avoidance_active']
    assert all(p.get('preview') for p in result['paths'])
    assert any(p['obstacle_blocked'] for p in result['paths'])
    assert any(not p['obstacle_blocked'] for p in result['paths'])
    diagnostic=decision_status('FOLLOW',True,False,result['paths'])
    assert diagnostic['scene']=='FOLLOW_GLOBAL' and diagnostic['candidate_counts']['collision']>0


def test_committed_blue_curve_does_not_disappear_before_steering_starts():
    road=LatticeRoad(rows(),['a']);pose=np.array([5.,0.,0.,0.])
    first=driving_plan(reference(),pose,[obstacle(x=25.)],road)
    old=first['selected'];assert old['maneuver_committed']
    # A temporarily clear scan at zero lateral displacement is not completion.
    held=driving_plan(reference(),pose,[],road,previous_offset=old['offset'],previous_path=old,avoiding=True)
    assert held['avoidance_active'] and not held['blocked']
    assert held['selected']['committed_hold'] and np.allclose(held['selected']['xy'],old['xy'])


def test_goal_connected_lane_selection_carries_already_feasible_world_curve():
    from morai_navigation.lattice_core import rebase_maneuver
    road=LatticeRoad(rows(),['a']);pose=np.array([5.,0.,0.,0.]);obs=[obstacle(x=25.)]
    cfg=LatticeConfig(target_limit=.75,step=.1)
    initial=driving_plan(reference(),pose,obs,road,cfg)
    assert initial['blocked'] and any(p['valid'] for p in initial['paths'])
    target=np.column_stack([np.arange(5.,90.,.4),np.full(len(np.arange(5.,90.,.4)),3.5)])
    carried=rebase_maneuver(initial['paths'],target,pose,obs,road,cfg)
    assert carried is not None and abs(carried['offset'])<.75
    selected=driving_plan(target,pose,obs,road,cfg,previous_offset=carried['offset'],previous_path=carried,avoiding=True,force_change=True)
    assert not selected['blocked'] and selected['selected']['committed_hold']
    assert np.allclose(selected['selected']['xy'],carried['xy'])


def test_old_short_global_segment_cannot_hide_front_obstacle_in_new_preview():
    road=LatticeRoad(rows(),['a'])
    old=driving_plan(reference(),[5.,0.,0.,8.],[],road)['selected']
    assert old['global_follow'] and old['xy'][-1,0]==30.
    # The old segment ends before the car; the NEW 25m preview sees the car.
    # Keeping the old straight segment here deferred avoidance until too late.
    obs=[obstacle(x=40.)]
    current=driving_plan(reference(),[14.,0.,0.,8.],obs,road,previous_path=old)
    assert current['avoidance_active'] and not current['blocked']
    assert current['selected']['offset']>3.
    assert any(p['offset']==0. and p['obstacle_blocked'] for p in current['paths'])
    from morai_navigation.lattice_core import revalidate_previous
    assert revalidate_previous(old,np.array([14.,0.,0.,8.]),obs,road,LatticeConfig()) is None
