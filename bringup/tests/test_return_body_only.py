"""Only global rejoin gains body protection; rolled-back avoidance stays intact."""
import copy,json,shlex
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest,yaml
from geometry_msgs.msg import Point,Vector3
from vehicle_state_interface_msgs.msg import TrackedObstacle
from morai_common.collision import collides
from morai_navigation.plan_contract import returning_path,GLOBAL_RETURN_STATUS
from morai_navigation.lattice_route_planner import LatticeRoutePlanner
from test_fast_global_return import follow_scene,update
from test_distance_candidate_selection import Road
from test_local_path_executor import executor
from test_candidate_handoff import bundle_for,fresh

ROOT=Path(__file__).resolve().parents[1]


def test_follow_changes_only_return_body_policy_and_keeps_braking_off():
    cfg=yaml.safe_load((ROOT/'src/morai_bringup/config/lattice_follow.yaml').read_text())
    for name in ('lattice_inspector','local_path_executor'):
        assert cfg[name]['ros__parameters']['polyline_local_paths'] is True
        assert cfg[name]['ros__parameters']['return_full_body_checks'] is True
    args=dict(t.split(':=',1)for t in shlex.split((ROOT/'run_lattice_follow.sh').read_text(),comments=True)if ':='in t)
    assert args['emergency_braking_enabled']=='false' and args['safety_latch_enabled']=='false'
    assert args['auto_start']=='false'


@pytest.mark.parametrize('status,expected',[('FOLLOW_LOCAL',False),('FOLLOW_GLOBAL',False),('RETURN_GLOBAL',True),
    ('RETURN_GLOBAL:BRAKING_PREFIX',True),(GLOBAL_RETURN_STATUS,True),(GLOBAL_RETURN_STATUS+':BRAKING_PREFIX',True)])
def test_return_phase_survives_existing_wire_variants(status,expected):
    assert returning_path(status) is expected


def return_scene(protected):
    core,pose,objects=follow_scene();core.cfg.return_full_body_checks=protected;core.road=Road()
    pose[1]=3.9;core.active['xy'][:,1]=3.9;core.active['offset']=3.9
    core.active.pop('finite_return_prefix',None)
    return core,pose,objects


def test_line_clear_body_collision_is_rejected_only_for_return():
    core,pose,objects=return_scene(False)
    _,out=update(core,pose,objects,0.,1);assert out['state']=='RETURN_GLOBAL'
    path=out['path'];p=path['xy'][-15]
    probe=dict(id=99,center=np.array([p[0],p[1]+.6,1.]),size=np.array([.2,.2,1.5]),yaw=0.)
    objects=[*objects,probe]
    assert core.validate(path,pose,objects)[0] and collides(path['xy'],path['yaw'],objects,core.cfg)
    core.cfg.return_full_body_checks=True
    assert core.validate(path,pose,objects)==(False,'FULL_BODY_COLLISION')
    avoidance=dict(path,return_path=False,swept_rejoin=False,priority_return=False,global_rejoin=False)
    assert core.validate(avoidance,pose,objects)[0]


def test_blocked_return_keeps_an_existing_clear_avoidance_instead_of_cutting_in():
    core,pose,objects=return_scene(True)
    objects.append(dict(id=99,center=np.array([45.,.6,1.]),size=np.array([.2,.2,1.5]),yaw=0.))
    result,out=update(core,pose,objects,0.,1)
    assert out['path'] is not None and out['state']=='FOLLOW_LOCAL' and out['speed_mps']>0
    assert out['path'].get('retained') and np.allclose(out['path']['xy'][:,1],3.9)
    assert not collides(out['path']['xy'],out['path']['yaw'],objects,core.cfg)


def test_clear_return_is_still_immediate_and_rechecks_remembered_occupancy():
    core,pose,objects=return_scene(True)
    pose[0]=25.
    result,out=update(core,pose,objects,0.,1)
    assert out['state']=='RETURN_GLOBAL' and out['path']['return_path']
    assert result['priority_global_return']['immediate_safe_return']
    assert not collides(out['path']['xy'],out['path']['yaw'],objects,core.cfg)
    p=out['path']['xy'][-15]
    core.avoidance_blockers[('track',99)]=dict(id=99,center=np.r_[p,1.],size=np.array([.2,.2,1.5]),yaw=0.)
    assert core.validate(out['path'],pose,objects)==(False,'FULL_BODY_COLLISION')


def test_vehicle_rear_must_clear_the_original_blocker_before_starting_return():
    core,pose,objects=return_scene(True)
    result,out=update(core,pose,objects,0.,1)
    assert not result['return_clearance']['rear_passed'] and result['return_clearance']['remaining_m']>0
    json.dumps(result['return_clearance'],allow_nan=False)
    assert out['state']=='FOLLOW_LOCAL' and out['path'] is not None and out['speed_mps']>0


def side_object(n,y=.8):
    obj=TrackedObstacle();obj.id=1;obj.pose.position=Point(x=10.,y=y,z=1.);obj.pose.orientation.w=1.
    obj.size=Vector3(x=.2,y=.2,z=1.5);obj.last_observed_stamp=n.objects.header.stamp
    obj.occupied_footprint=[Point(x=x,y=b)for x,b in [(9.9,y-.1),(10.1,y-.1),(10.1,y+.1),(9.9,y+.1)]]
    n.objects.objects=[obj]


@pytest.mark.parametrize('phase',['RETURN_GLOBAL',GLOBAL_RETURN_STATUS,'RETURN_GLOBAL:BRAKING_PREFIX'])
def test_executor_blocks_full_return_and_never_crops_a_blocked_merge(executor,phase):
    n=executor;n.cfg.polyline_local_paths=True;n.cfg.return_full_body_checks=True;n.collision_prefix_enabled=True
    proposal=copy.deepcopy(n.candidate);proposal.status=phase;n.on_candidate(proposal);n.tick()
    assert n.output.msg.valid
    side_object(n);fresh(n);n.tick()
    assert n.output.msg.blocked and not n.output.msg.valid and not n.output.msg.poses
    assert 'FULL_BODY_COLLISION'in n.output.msg.status
    status=json.loads(n.status_pub.msg.data)
    assert 'collision_braking_prefix'not in status and 'checked_forward_remainder'not in status


def test_executor_ordinary_avoidance_still_uses_requested_line_policy(executor):
    n=executor;n.cfg.polyline_local_paths=True;n.cfg.return_full_body_checks=True
    proposal=copy.deepcopy(n.candidate);proposal.status='FOLLOW_LOCAL';n.on_candidate(proposal)
    side_object(n);fresh(n);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked and n.output.msg.target_speed_mps>0


def test_current_body_overlap_during_return_cannot_select_an_unchecked_escape(executor):
    n=executor;n.cfg.return_full_body_checks=True;n.retain_avoidance_until_blocked=True
    old=bundle_for(n,indices=(4,));n.on_candidates(old);fresh(n);n.tick()
    incoming=bundle_for(n,indices=(2,));incoming.header.stamp=n.get_clock().now().to_msg()
    incoming.preferred_band=-1;incoming.indices=[3]
    incoming.plans[0].header=copy.deepcopy(incoming.header);incoming.plans[0].status='RETURN_GLOBAL'
    side_object(n)
    obj=n.objects.objects[0];obj.pose.position.x-=8.
    for p in obj.occupied_footprint:p.x-=8.
    n.on_candidates(incoming);fresh(n);n.tick()
    assert n.output.msg.blocked and 'CURRENT_BODY_OCCUPIED'in n.output.msg.status


def test_return_checks_predicted_motion_even_with_no_present_line_contact(executor):
    from test_execution_continuity import obstacle
    n=executor;n.cfg.polyline_local_paths=True;n.cfg.return_full_body_checks=True
    proposal=copy.deepcopy(n.candidate);proposal.status='RETURN_GLOBAL';n.on_candidate(proposal)
    obstacle(n,x=10.,y=7.,vy=-2.);fresh(n);n.tick()
    assert n.output.msg.blocked and 'FULL_BODY_COLLISION'in n.output.msg.status


def test_late_return_obstacle_can_fall_back_to_the_previous_avoidance(executor):
    n=executor;n.cfg.return_full_body_checks=True;n.retain_avoidance_until_blocked=True
    old=bundle_for(n,indices=(4,));n.on_candidates(old);fresh(n);n.tick();old_source=n.candidate
    incoming=bundle_for(n,indices=(2,));incoming.header.stamp=n.get_clock().now().to_msg()
    incoming.preferred_band=-1;incoming.indices=[3]
    incoming.plans[0].header=copy.deepcopy(incoming.header);incoming.plans[0].status='RETURN_GLOBAL'
    side_object(n,y=-.7);n.on_candidates(incoming);fresh(n);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked and n.output.msg.status=='FOLLOW_LOCAL'
    assert n.candidate is old_source


def test_planner_never_offers_a_partial_blocked_return_as_a_collision_prefix():
    stub=SimpleNamespace(cfg=SimpleNamespace(return_full_body_checks=True),collision_prefix_enabled=True)
    assert LatticeRoutePlanner.retain_checked_collision_prefix(stub,dict(state='RETURN_GLOBAL'),None,None,None) is None


def test_cached_return_does_not_hide_a_new_obstacle_by_cutting_its_tail(monkeypatch):
    core,pose,objects=return_scene(True);pose[0]=25.;core.avoidance_distance_enabled=True
    _,out=update(core,pose,objects,0.,1);assert out['state']=='RETURN_GLOBAL'
    objects.append(dict(id=99,center=np.array([40.,.6,1.]),size=np.array([.2,.2,1.5]),yaw=0.))
    def forbidden(*a,**kw):pytest.fail('An occupied return cannot become a partial merge')
    monkeypatch.setattr('morai_navigation.local_route_core.checked_collision_prefix',forbidden)
    assert core.committed(pose,objects,25.,35.) is None
