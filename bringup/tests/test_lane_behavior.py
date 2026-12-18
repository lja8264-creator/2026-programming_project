import json
import numpy as np
import pytest
from morai_navigation.planner_core import Planner
from morai_navigation.lane_behavior import LaneBehavior


def make_policy(tmp_path,return_lane=True,goal_y=0.):
    rows=[{'idx':'a','from_node_idx':'a0','to_node_idx':'a1','points':[[float(x),0.,0.] for x in range(101)],'can_move_left_lane':True,'left_lane_change_dst_link_idx':'b'},
          {'idx':'b','from_node_idx':'b0','to_node_idx':'b1','points':[[float(x),3.5,0.] for x in range(101)],'can_move_right_lane':return_lane,'right_lane_change_dst_link_idx':'a'}]
    nodes=[{'idx':k,'point':p} for k,p in [('a0',[0,0,0]),('a1',[100,0,0]),('b0',[0,3.5,0]),('b1',[100,3.5,0])]]
    (tmp_path/'link_set.json').write_text(json.dumps(rows));(tmp_path/'node_set.json').write_text(json.dumps(nodes))
    planner=Planner(tmp_path/'link_set.json');ref,ids=planner.route([5.,0.,0.],[90.,goal_y,0.])
    policy=LaneBehavior(planner);policy.reset(ref,ids);return policy,ref


def car(x,y):return {'center':np.array([x,y]),'size':np.array([4.,1.8]),'yaw':0.}


def test_clear_global_path_is_preserved_and_change_requires_time_gain(tmp_path):
    policy,ref=make_policy(tmp_path)
    policy.baseline[:,1]=.1*np.sin(policy.baseline[:,0]);policy.baseline[-1,1]=0.
    d=policy.update(np.array([5.,0.,0.,30/3.6]),[],0.)
    assert d.mode=='KEEP_LANE' and d.lane=='a'
    assert np.max(np.abs(d.reference[:,1]))>.09
    d=policy.update(np.array([5.,0.,0.,30/3.6]),[car(25.,0.)],2.)
    assert d.changing and d.lane=='b'
    costs={c['lane']:c['eta_s'] for c in d.candidates if c['eligible']}
    assert costs['a']-costs['b']>=2.


def test_avoidance_commits_then_immediately_returns_when_global_path_is_clear(tmp_path):
    policy,_=make_policy(tmp_path);pose=np.array([5.,0.,0.,4.])
    first=policy.update(pose,[car(25.,0.)],0.);assert first.changing
    assert 'a' not in first.target_members
    same=policy.update(np.array([12.,1.,.1,4.]),[],1.)
    assert same.revision==first.revision and same.changing
    policy.update(np.array([24.,3.5,0.,4.]),[],2.)
    done=policy.update(np.array([25.,3.5,0.,4.]),[],2.6)
    assert done.mode=='RETURNING' and done.lane=='a'
    assert np.allclose(done.reference[:,1],0.)
    later=policy.update(np.array([30.,3.5,0.,4.]),[],3.7)
    assert later.mode=='RETURNING' and later.revision==done.revision
    assert np.allclose(later.reference[-1],[90.,0.])


def test_rear_gap_and_destination_connectivity_gate_adjacent_choice(tmp_path):
    policy,_=make_policy(tmp_path)
    d=policy.update(np.array([5.,0.,0.,30/3.6]),[car(25.,0.),car(-2.,3.5)],0.)
    assert d.lane=='a'
    rejected=next(c for c in d.candidates if c['lane']=='b')
    assert rejected['goal_connected'] and not rejected['eligible'] and 'Rear gap' in rejected['rejection']
    policy,_=make_policy(tmp_path,return_lane=False)
    d=policy.update(np.array([5.,0.,0.,4.]),[car(25.,0.)],0.)
    assert d.lane=='a'
    assert not next(c for c in d.candidates if c['lane']=='b')['goal_connected']


def test_old_lane_obstacle_ahead_does_not_stop_completed_new_lane(tmp_path):
    from morai_navigation.lattice_core import driving_plan,LatticeConfig
    from morai_navigation.lattice_road import LatticeRoad
    policy,_=make_policy(tmp_path);obstacles=[car(40.,0.)]
    assert policy.update(np.array([15.,0.,0.,4.]),obstacles,0.).changing
    policy.update(np.array([24.,3.5,0.,4.]),obstacles,2.)
    pose=np.array([25.,3.5,0.,4.])
    decision=policy.update(pose,obstacles,2.6)
    road=LatticeRoad(list(policy.planner.links.values()),decision.links)
    result=driving_plan(decision.reference,pose,obstacles,road,LatticeConfig())
    assert decision.mode=='KEEP_NEW_LANE'
    assert not result['blocked'] and not result['avoidance_active']
    assert np.allclose(result['selected']['xy'][:50,1],3.5)


def test_required_global_lane_change_completes_in_target_lane(tmp_path):
    from morai_navigation.lattice_core import driving_plan,LatticeConfig
    from morai_navigation.lattice_road import LatticeRoad
    policy,ref=make_policy(tmp_path,goal_y=3.5)
    start=max(5.,float(ref[ref[:,1]>.5][0,0])-8.)
    d=policy.update(np.array([start,0.,0.,4.]),[],0.)
    assert not d.changing and d.route_change and d.mode=='FOLLOW_GLOBAL'
    result=driving_plan(d.reference,np.array([start,0.,0.,4.]),[],
                        LatticeRoad(list(policy.planner.links.values()),d.links),LatticeConfig())
    assert not result['blocked'] and not result['avoidance_active']
    assert all(p.get('preview') for p in result['paths'])
    before=policy.update(np.array([start+1.,0.,0.,4.]),[],1.)
    assert not before.changing and before.route_change
    policy.update(np.array([85.,3.5,0.,4.]),[],2.)
    after=policy.update(np.array([86.,3.5,0.,4.]),[],2.6)
    assert after.mode=='KEEP_LANE' and after.lane=='b' and not after.route_change
    assert np.allclose(after.reference[-1],[90.,3.5])
    assert np.all(after.reference[:,1]>3.)  # Preserve the mission's final curve.


def test_alternative_route_keeps_intermediate_user_waypoint(tmp_path):
    policy,_=make_policy(tmp_path)
    first,ids1=policy.planner.route([5.,0.,0.],[40.,0.,0.])
    second,ids2=policy.planner.route([40.,0.,0.],[90.,3.5,0.])
    ref=np.vstack([first,second[1:]])
    policy.reset(ref,ids1+ids2,[(40.,0.,0.),(90.,3.5,0.)])
    alternate,_,_,_=policy._route(np.array([5.,0.,0.,4.]),'b')
    assert np.min(np.linalg.norm(alternate-[40.,0.],axis=1))<.5
    assert np.allclose(alternate[-1],[90.,3.5])


def test_endpoint_retains_tangent_without_false_arrival_in_parallel_lane(tmp_path):
    from morai_navigation.lattice_core import driving_plan,LatticeConfig
    policy,_=make_policy(tmp_path)
    # Reproduce the 1Hz behavior refresh after driving to/past the last sample.
    for now,x in enumerate(range(5,90,5)):
        policy.update(np.array([float(x),0.,0.,4.]),[],float(now))
    for now,x,y in [(20.,90.,0.),(22.,90.,0.),(24.,93.,0.),(26.,90.,3.5)]:
        pose=np.array([x,y,0.,0.])
        decision=policy.update(pose,[],now)
        assert len(decision.reference)>=3
        assert np.isfinite(decision.reference).all()
        # No road check is needed at the terminal distance branch.
        result=driving_plan(decision.reference,pose,[],None,LatticeConfig())
        reached=abs(x-90.)<.8 and abs(y)<.8
        assert result['finished']==reached
        assert result['blocked']!=reached


def test_blocked_current_lane_cannot_beat_longer_executable_detour(tmp_path):
    from morai_navigation.lattice_core import driving_plan,LatticeConfig
    from morai_navigation.lattice_road import LatticeRoad
    make_policy(tmp_path,return_lane=False)
    rows=json.loads((tmp_path/'link_set.json').read_text())
    corners=np.array([[100.,3.5,0.],[150.,3.5,0.],[150.,-100.,0.],[0.,-100.,0.],[0.,0.,0.]])
    loop=np.vstack([np.linspace(a,b,int(np.linalg.norm(b-a))+2)[:-1]
                    for a,b in zip(corners,corners[1:])]+[corners[-1:]])
    rows.append({'idx':'return_loop','from_node_idx':'b1','to_node_idx':'a0',
                 'points':loop.tolist()})
    (tmp_path/'link_set.json').write_text(json.dumps(rows))
    planner=Planner(tmp_path/'link_set.json');ref,ids=planner.route([5.,0.,0.],[90.,0.,0.])
    policy=LaneBehavior(planner);policy.reset(ref,ids)
    pose=np.array([5.,0.,0.,0.]);obstacles=[car(25.,0.)]
    keep=policy.update(pose,obstacles,0.)
    assert keep.lane=='a'  # The optimistic finite ETA favors the blocked lane.
    costs={m['lane']:m['eta_s'] for m in keep.candidates if m['eligible']}
    assert costs['b']>costs['a']
    cfg=LatticeConfig(target_limit=.75,step=.1)
    road=LatticeRoad(rows,ids)
    before=driving_plan(keep.reference,pose,obstacles,road,cfg)
    assert before['blocked'] and any(p['valid'] and not p['selectable'] for p in before['paths'])
    # Feasibility feedback must bypass the 1Hz timer and optional time-gain gate.
    change=policy.update(pose,obstacles,.1,current_lane_blocked=True)
    assert change.changing and change.lane=='b'
    assert not next(m for m in change.candidates if m['lane']=='a')['eligible']
    after=driving_plan(change.reference,pose,obstacles,LatticeRoad(rows,set(ids)|set(change.links)),cfg,force_change=True)
    assert not after['blocked'] and after['selected']['valid']


def test_block_feedback_preserves_rear_gap_and_goal_connectivity(tmp_path):
    policy,_=make_policy(tmp_path)
    with pytest.raises(ValueError,match='No goal-connected lane'):
        policy.update(np.array([5.,0.,0.,4.]),[car(25.,0.),car(-2.,3.5)],0.,current_lane_blocked=True)
    policy,_=make_policy(tmp_path,return_lane=False)
    with pytest.raises(ValueError,match='No goal-connected lane'):
        policy.update(np.array([5.,0.,0.,4.]),[car(25.,0.)],0.,current_lane_blocked=True)


def completed_avoidance(tmp_path):
    policy,_=make_policy(tmp_path);obstacles=[car(25.,0.)]
    assert policy.update(np.array([5.,0.,0.,4.]),obstacles,0.).changing
    policy.update(np.array([24.,3.5,0.,4.]),obstacles,2.)
    assert policy.update(np.array([25.,3.5,0.,4.]),obstacles,2.6).mode=='KEEP_NEW_LANE'
    return policy,obstacles


def test_returns_to_original_global_path_only_after_clear_confirmation(tmp_path):
    from morai_navigation.lattice_core import driving_plan,LatticeConfig
    from morai_navigation.lattice_road import LatticeRoad
    policy,obstacles=completed_avoidance(tmp_path)
    policy.return_clear_time=1.  # Optional confirmation remains configurable.
    blocked=policy.update(np.array([30.,3.5,0.,4.]),obstacles,6.)
    assert blocked.mode=='KEEP_NEW_LANE' and policy.global_clear_since is None
    # The passed car must also be far enough behind the return entry.
    assert policy.update(np.array([40.,3.5,0.,4.]),obstacles,8.).mode=='KEEP_NEW_LANE'
    assert policy.update(np.array([41.,3.5,0.,4.]),obstacles,8.5).mode=='KEEP_NEW_LANE'
    pose=np.array([42.,3.5,0.,4.])
    returning=policy.update(pose,obstacles,9.1)
    assert returning.mode=='RETURNING' and returning.changing and returning.lane=='a'
    assert np.allclose(returning.reference[:,1],0.)
    assert returning.reference[0,0]>39.  # Original mission progress stayed current.
    road=LatticeRoad(list(policy.planner.links.values()),returning.links)
    result=driving_plan(returning.reference,pose,obstacles,road,LatticeConfig(target_limit=.75,step=.1),force_change=True)
    assert not result['blocked'] and result['selected']['valid']
    policy.update(np.array([60.,0.,0.,4.]),obstacles,10.)
    done=policy.update(np.array([61.,0.,0.,4.]),obstacles,10.6)
    assert done.mode=='KEEP_LANE' and not done.changing and not policy.has_changed
    assert np.allclose(done.reference[:,1],0.)


def test_global_clear_flicker_and_rear_vehicle_delay_return(tmp_path):
    policy,obstacles=completed_avoidance(tmp_path)
    policy.return_clear_time=1.
    policy.update(np.array([40.,3.5,0.,4.]),obstacles,8.)
    close_rear=[car(38.,0.)]
    assert policy.update(np.array([41.,3.5,0.,4.]),close_rear,8.7).mode=='KEEP_NEW_LANE'
    assert policy.global_clear_since is None
    assert policy.update(np.array([42.,3.5,0.,4.]),obstacles,9.).mode=='KEEP_NEW_LANE'
    assert policy.update(np.array([42.5,3.5,0.,4.]),obstacles,9.5).mode=='KEEP_NEW_LANE'
    assert policy.update(np.array([43.,3.5,0.,4.]),obstacles,10.1).mode=='RETURNING'


def test_return_entry_is_revalidated_and_can_be_rejected_before_entry(tmp_path):
    from morai_navigation.lattice_core import driving_plan,LatticeConfig
    from morai_navigation.lattice_road import LatticeRoad
    policy,obstacles=completed_avoidance(tmp_path)
    pose=np.array([40.,3.5,0.,4.]);policy.update(pose,obstacles,8.)
    returning=policy.update(pose,obstacles,9.1)
    assert returning.mode=='RETURNING'
    wall={'center':np.array([53.,0.]),'size':np.array([4.,20.]),'yaw':0.}
    result=driving_plan(returning.reference,pose,[wall],LatticeRoad(list(policy.planner.links.values()),returning.links),
                        LatticeConfig(target_limit=.75,step=.1),force_change=True)
    assert result['blocked']
    kept=policy.reject_before_entry(pose,9.2)
    assert kept is not None and not kept.changing and kept.lane=='b'
    assert policy.global_clear_since is None
    assert policy.update(pose,obstacles,9.3).mode!='RETURNING'


def test_sensor_gap_does_not_count_as_clear_global_observations(tmp_path):
    policy,obstacles=completed_avoidance(tmp_path);pose=np.array([40.,3.5,0.,4.])
    policy.return_clear_time=1.
    policy.update(pose,obstacles,8.)
    assert policy.global_clear_since==8.
    policy.observation_unavailable()
    assert policy.update(pose,obstacles,20.).mode=='KEEP_NEW_LANE'
    assert policy.global_clear_since==20.
    assert policy.update(pose,obstacles,20.5).mode=='KEEP_NEW_LANE'
    assert policy.update(pose,obstacles,21.1).mode=='RETURNING'


def three_lane_avoidance(tmp_path):
    rows=[];nodes=[]
    for index,key in enumerate(('a','b','c')):
        y=3.5*index
        row={'idx':key,'from_node_idx':key+'0','to_node_idx':key+'1',
             'points':[[float(x),y,0.] for x in range(101)]}
        if index<2:row.update(can_move_left_lane=True,left_lane_change_dst_link_idx=('b','c')[index])
        if index>0:row.update(can_move_right_lane=True,right_lane_change_dst_link_idx=('a','b')[index-1])
        rows.append(row);nodes.extend([{'idx':key+'0','point':[0.,y,0.]},{'idx':key+'1','point':[100.,y,0.]}])
    (tmp_path/'link_set.json').write_text(json.dumps(rows));(tmp_path/'node_set.json').write_text(json.dumps(nodes))
    planner=Planner(tmp_path/'link_set.json');ref,ids=planner.route([5.,0.,0.],[90.,0.,0.])
    policy=LaneBehavior(planner);policy.reset(ref,ids)
    assert policy.update(np.array([5.,0.,0.,4.]),[car(25.,0.)],0.).lane=='b'
    policy.update(np.array([24.,3.5,0.,4.]),[car(25.,0.)],2.)
    assert policy.update(np.array([25.,3.5,0.,4.]),[car(25.,0.)],2.6).mode=='KEEP_NEW_LANE'
    return policy,rows


def test_blocked_global_return_immediately_searches_other_feasible_lanes(tmp_path):
    from morai_navigation.lattice_core import driving_plan,LatticeConfig
    from morai_navigation.lattice_road import LatticeRoad
    policy,rows=three_lane_avoidance(tmp_path);pose=np.array([25.,3.5,0.,4.])
    objects=[car(55.,0.),car(55.,3.5)]
    # Just 0.1s after completing avoidance: no cooldown may suppress lane C.
    decision=policy.update(pose,objects,2.7,current_lane_blocked=True,avoidance_requested=True)
    assert policy.return_blocked and decision.changing and decision.lane=='c'
    result=driving_plan(decision.reference,pose,objects,LatticeRoad(rows,decision.links),
                        LatticeConfig(target_limit=.75,step=.1),force_change=True)
    assert not result['blocked']


def test_blocked_global_return_can_keep_clear_current_lane_after_comparing_alternatives(tmp_path):
    policy,_=three_lane_avoidance(tmp_path)
    decision=policy.update(np.array([25.,3.5,0.,4.]),[car(55.,0.)],2.7,avoidance_requested=False)
    assert policy.return_blocked and decision.lane=='b' and not decision.changing
    assert any(m['lane']=='c' and m['eligible'] for m in decision.candidates)


def test_far_large_object_is_not_clamped_into_the_return_preview(tmp_path):
    policy,ref=make_policy(tmp_path)
    ob={'center':np.array([60.,0.]),'size':np.array([20.,1.8]),'yaw':0.}
    lead,_,delay=policy.traffic(ref,np.array([5.,0.,0.,4.]),[ob])
    assert lead==pytest.approx(41.5) and delay==0.
