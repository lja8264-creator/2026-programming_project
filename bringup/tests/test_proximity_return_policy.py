"""Distance-aware approach keeps a checked stop endpoint and safe return priority."""
import math
import numpy as np
import pytest
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_inspection import InspectionConfig, inspect_candidates
from morai_navigation.maneuver_connector import fit_maneuver, maneuver_prefix, ManeuverSettings


class Road:
    def contains(self, points, yaw): return bool((abs(points[:, :, 1]) < 8.).all())


def scene():
    ref = np.c_[np.arange(0., 200.25, .25), np.zeros(801)]
    cfg = InspectionConfig(transition=16.)
    return LocalRouteSelector(ref, Road(), cfg, prefix_braking=(.85, 1.), fixed_cruise_speed=True,
                              avoidance_distance_enabled=True, prioritize_global_return=True)


def obstacle(x=32., width=1.8, id=1):
    return dict(id=id, center=np.array([x, 0., 1.]), size=np.array([4., width, 1.5]), yaw=0.)


def update(core, pose, objects, now=0., scan=1):
    pose=np.asarray(pose, float)
    result=inspect_candidates(pose, objects, core.cfg, core.reference, reference_source='GLOBAL_PATH')
    return result, core.update(result, pose, objects, now, scan)


@pytest.mark.parametrize('width', [1.8, 40.])
def test_far_object_uses_checked_global_approach_without_forgetting_the_blocked_tail(width):
    core=scene(); pose=np.array([0., 0., 0., 3.]); objects=[obstacle(width=width)]
    result, execution=update(core, pose, objects)
    path=execution['path']
    assert result['global_path_safety']['blocked']
    assert result['obstacle_interaction']['decision']=='APPROACH_FAR_OBSTACLE'
    assert execution['state']=='FOLLOW_GLOBAL' and not execution['terminal']
    assert path['braking_prefix'] and path['window_limited']
    assert core.validate(path, pose, objects)==(True, 'VALIDATED')
    assert 0.<execution['speed_mps']<=core.finite_prefix_speed(path, pose, core.cfg.cruise_mps)
    assert path['xy'][-1, 0]<objects[0]['center'][0]-core.cfg.front
    assert core.pass_station is None and not core.avoidance_blockers
    assert result['selected_index'] is None
    if width==40.: assert all(p['state']=='RED' for p in result['paths'])


def test_approach_transitions_to_actual_blue_avoidance_at_the_computed_range():
    core=scene(); objects=[obstacle()]
    update(core, [0., 0., 0., 3.], objects)
    result, execution=update(core, [10., 0., 0., 3.], objects, .2, 2)
    assert execution['state']=='FOLLOW_LOCAL'
    assert result['paths'][result['selected_index']]['state']=='BLUE'
    assert core.validate(execution['path'], np.array([10., 0., 0., 3.]), objects)[0]
    assert core.pass_station>objects[0]['center'][0]


def test_near_full_blockage_still_requests_stop():
    core=scene(); _, execution=update(core, [10., 0., 0., 3.], [obstacle(width=40.)])
    assert execution['path'] is None and execution['speed_mps']==0.
    assert execution['reason']=='ALL_CANDIDATES_OBSTRUCTED'


def test_high_speed_increases_range_instead_of_blindly_waiting_for_twenty_metres():
    core=scene(); slow=core.avoidance_trigger_distance(3.); fast=core.avoidance_trigger_distance(30/3.6)
    assert slow==pytest.approx(core.cfg.transition+core.cfg.front)
    assert fast>=core.cfg.front+(30/3.6)*.85+(30/3.6)**2/2
    result, execution=update(core, [0., 0., 0., 30/3.6], [obstacle()])
    assert result['obstacle_interaction']['decision']!='APPROACH_FAR_OBSTACLE'
    assert execution['state']=='FOLLOW_LOCAL'


def test_user_minimum_cannot_shorten_braking_distance():
    core=scene(); core.avoidance_trigger_min_m=1.
    assert core.avoidance_trigger_distance(8.)>40.
    core.avoidance_trigger_min_m=50.
    assert core.avoidance_trigger_distance(3.)==50.


def test_slower_approach_arrival_cannot_ignore_a_crossing_dynamic_object():
    core=scene()
    crossing=dict(id=2, center=np.array([6., -36.5, 1.]), size=np.array([.5, .5, 1.5]),
                  yaw=0., velocity=np.array([0., 10.]))
    result, execution=update(core, [0., 0., 0., .5], [obstacle(27.), crossing])
    audit=result['obstacle_interaction']['approach_validation']
    assert not audit['capped_target_prediction_clear']
    assert result['obstacle_interaction']['decision']!='APPROACH_FAR_OBSTACLE'


def test_distant_second_static_blocker_does_not_extend_the_current_pass_memory():
    core=scene(); first=obstacle(18.); later=obstacle(34., id=2)
    result, execution=update(core, [0., 0., 0., 3.], [first, later])
    assert execution['path'] is not None
    assert result['obstacle_interaction']['encounter_blocker_ids']==[1]
    assert core.pass_station<30. and set(core.avoidance_blockers)=={('track', 1)}
    assert core.validate(execution['path'], np.array([0., 0., 0., 3.]), [first, later])[0]


@pytest.mark.parametrize('fault', ['road', 'current_body', 'input'])
def test_no_object_or_far_object_cannot_bypass_input_current_body_or_road_checks(fault):
    core=scene(); pose=np.array([0., 0., 0., 3.]); objects=[obstacle()]
    if fault=='road': core.road=None; objects=[]
    if fault=='current_body': objects.append(obstacle(0., id=3))
    result=inspect_candidates(pose, objects, core.cfg, core.reference, reference_source='GLOBAL_PATH')
    if fault=='input': result['input_valid']=False
    execution=core.update(result, pose, objects, 0., 1)
    assert execution['path'] is None and execution['speed_mps']==0.


def returning_scene():
    core=scene(); pose=np.array([20., 3.9, 0., 3.])
    connector=fit_maneuver(core.reference, pose, [], core.road, core.cfg, 20., 35., 70.,
                           ManeuverSettings(max_solve_s=.3), validate=core.validate)
    assert connector is not None
    core.active=maneuver_prefix(connector, core.reference, core.arc, pose, 20., 35., core.cfg)
    core.pass_station=30.; core.mode='FOLLOW_LOCAL'
    i=int(np.argmin(abs(connector['xy'][:, 0]-40.)))
    return core, np.r_[connector['xy'][i], connector['yaw'][i], 3.], connector


def test_confirmed_safe_global_join_preempts_a_late_saved_maneuver_and_remains_committed():
    core, pose, old=returning_scene()
    for now, scan in ((0., 1), (.2, 2)):
        _, execution=update(core, pose, [], now, scan)
        assert execution['state']=='FOLLOW_LOCAL'
    result, execution=update(core, pose, [], .4, 3)
    assert pose[0]<old['return_start_station']
    assert execution['state']=='RETURN_GLOBAL' and execution['path']['priority_return']
    assert execution['path']['offset']==0. and core.pass_station==30.
    assert core.validate(execution['path'], pose, [])[0]
    world=execution['path']['xy'].copy()
    _, kept=update(core, pose, [], .6, 4)
    assert kept['state']=='RETURN_GLOBAL' and kept['path']['retained']
    np.testing.assert_array_equal(kept['path']['xy'], world)


def test_missing_obstacle_before_pass_gate_cannot_request_early_return():
    core, pose, old=returning_scene(); core.pass_station=50.
    for now, scan in ((0., 1), (.2, 2), (.4, 3)):
        result, execution=update(core, pose, [], now, scan)
        assert execution['state']=='FOLLOW_LOCAL'
        assert not result['priority_global_return']['confirmed']
    assert core.pass_station==50.


def test_duplicate_scans_do_not_confirm_global_return():
    core, pose, old=returning_scene()
    for now in (0., .2, .4, .6):
        result, execution=update(core, pose, [], now, 1)
        assert execution['state']=='FOLLOW_LOCAL'
    assert core.return_scans==1


def test_new_obstacle_in_the_join_cancels_return_confirmation():
    core, pose, old=returning_scene()
    update(core, pose, [], 0., 1); update(core, pose, [], .2, 2)
    obj=obstacle(50., id=9)
    result, execution=update(core, pose, [obj], .4, 3)
    assert not result['priority_global_return']['confirmed']
    assert execution['state']!='RETURN_GLOBAL'
    if execution['path'] is not None: assert core.validate(execution['path'], pose, [obj])[0]


def test_return_confirmation_restarts_after_a_gap_or_backwards_scan():
    core=scene()
    assert not core.confirm_return(True, 0., 1)
    assert not core.confirm_return(True, .2, 2)
    assert not core.confirm_return(True, .7, 3)
    assert core.return_scans==1
    assert not core.confirm_return(True, .8, 2)
    assert core.return_scans==0


def test_kinematic_loop_approaches_avoids_then_rejoins_without_body_collision():
    from morai_navigation.follower_core import Follower
    from morai_navigation.speed_profile import route_speed_limit
    from morai_common.collision import collides
    core=scene(); objects=[obstacle()]; pose=np.array([0., 0., 0., 3.])
    steer=0.; states=[]; execution=None
    for k in range(1200):
        if k%2==0:
            result, execution=update(core, pose, objects, k*.05, k+1)
            assert execution['path'] is not None, (pose, execution)
            path=execution['path']
            follower=Follower(np.c_[path['xy'],np.zeros((len(path['xy']),2))],30.,sign=1.,
                curvature_lookahead=True,steering_rate_per_second=2.,terminal=execution['terminal'])
            follower.steer=steer
            if not states or states[-1]!=execution['state']:states.append(execution['state'])
            geometry_cap=route_speed_limit(path['xy'],30.,execution['terminal'],deceleration=1.,
                lateral_acceleration=1.5,front_buffer=core.cfg.front)/3.6
        desired,steer,stop=follower.command(pose,0,.05)
        assert not stop, follower.reason
        target=min(desired/3.6,execution['speed_mps'],geometry_cap)
        pose[3]+=np.clip(target-pose[3],-.1,.05)
        pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*.05
        pose[2]+=pose[3]/2.7*math.tan(steer*math.radians(36.25))*.05
        assert not collides(pose[None,:2],pose[None,2],objects,core.cfg)
        if pose[0]>80.:break
    assert pose[0]>80. and abs(pose[1])<.35
    assert states==['FOLLOW_GLOBAL','FOLLOW_LOCAL','RETURN_GLOBAL','FOLLOW_GLOBAL']
