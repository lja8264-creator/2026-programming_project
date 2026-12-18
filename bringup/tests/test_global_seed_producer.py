"""Optional geometry persistence must not grant or interrupt driving permission."""
import copy,hashlib,json
from threading import Event
from pathlib import Path
from vehicle_state_interface_msgs.msg import LocalPlan
import morai_navigation.lattice_route_planner as module
from morai_navigation.global_curve_seed import make_context
from test_preview_latest_inputs import node


def enabled(n,route,tmp_path):
    n.global_seed_path=tmp_path/'seed.json'
    n.global_seed_map_digest=hashlib.sha256(json.dumps(n.map_rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    n.on_route(copy.deepcopy(route))


def test_only_timeless_geometry_is_saved_after_checked_global_publication(node,tmp_path):
    n,*_,route=node;enabled(n,route,tmp_path);n.tick()
    assert n.output.message.valid and not n.output.message.blocked
    n.global_seed_save.result(timeout=2.)
    data=json.loads(n.global_seed_path.read_text())
    assert set(data)=={'version','context','poses'} and data['version']==1
    assert not any(key in data for key in ('header','obstacle_stamp','valid','blocked','target_speed_mps'))
    assert len(data['poses'])>3 and data['context']['route_links']==['a']
    n.on_route(copy.deepcopy(route))
    assert n.selector.pending_global_geometry_seed is not None
    assert n.global_seed_status=='MEMORY_GEOMETRY_ONLY'
    # A restarted planner has no in-process geometry and must validate the
    # bounded, context-matched disk payload as a proposal instead.
    n.selector=None;n.on_route(copy.deepcopy(route))
    assert n.global_seed_status=='SEED_LOADED'


def test_different_goal_and_invalid_cache_are_misses_not_stop_permissions(node,tmp_path):
    n,state,objects,route=node;enabled(n,route,tmp_path);n.tick()
    n.global_seed_save.result(timeout=2.)
    changed=copy.deepcopy(route);changed.poses[-1].pose.position.x+=.25;n.on_route(changed)
    assert n.selector.pending_global_geometry_seed is None and n.global_seed_status=='SEED_CONTEXT_MISMATCH'
    n.global_seed_path.write_text('incomplete non-JSON cache');n.on_route(copy.deepcopy(route))
    assert n.selector.pending_global_geometry_seed is None
    fresh=copy.deepcopy(state);fresh.header.stamp=n.get_clock().now().to_msg()
    current=copy.deepcopy(objects);current.header.stamp=copy.deepcopy(fresh.header.stamp)
    n.on_state(fresh);n.on_obstacles(current)
    n.tick();assert n.output.message.valid and not n.output.message.blocked


def test_cache_failure_cannot_turn_a_successfully_published_global_path_into_stop(monkeypatch,node,tmp_path):
    n,*_,route=node;enabled(n,route,tmp_path)
    def failed(*args):raise OSError('isolated unavailable cache')
    monkeypatch.setattr(module,'save_seed',failed);n.tick()
    assert n.output.message.valid and n.output.message.target_speed_mps>0.
    try:n.global_seed_save.result(timeout=2.)
    except OSError:pass
    n.save_global_geometry_seed(dict(state='STOPPED',path=None),LocalPlan())
    assert n.global_seed_status.startswith('SEED_SAVE_FAILED:')


def test_local_avoidance_or_invalid_output_is_never_persisted(node,tmp_path):
    n,*_,route=node;enabled(n,route,tmp_path)
    plan=LocalPlan();plan.valid=True;plan.blocked=False
    n.save_global_geometry_seed(dict(state='FOLLOW_LOCAL',path=dict(global_follow=True)),plan)
    assert not n.global_seed_path.exists()
    plan.blocked=True
    n.save_global_geometry_seed(dict(state='FOLLOW_GLOBAL',path=dict(global_follow=True)),plan)
    assert not n.global_seed_path.exists()


def test_blocked_disk_writer_cannot_stall_new_path_output_or_queue_old_geometry(monkeypatch,node,tmp_path):
    n,state,objects,route=node;enabled(n,route,tmp_path);entered=Event();release=Event();calls=[]
    def slow(*args):
        calls.append(1);entered.set();release.wait(3.)
    monkeypatch.setattr(module,'save_seed',slow)
    try:
        n.tick();assert entered.wait(1.)
        first=n.output.message;pending=n.global_seed_save
        fresh=copy.deepcopy(state);fresh.header.stamp=n.get_clock().now().to_msg()
        current=copy.deepcopy(objects);current.header.stamp=copy.deepcopy(fresh.header.stamp)
        n.on_state(fresh);n.on_obstacles(current);n.tick()
        assert n.output.message is not first and n.output.message.valid and not n.output.message.blocked
        assert n.global_seed_save is pending and not pending.done() and calls==[1]
    finally:
        release.set()
        if n.global_seed_save is not None:n.global_seed_save.result(timeout=2.)
