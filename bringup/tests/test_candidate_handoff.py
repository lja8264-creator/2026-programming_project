"""Real selector/executor geometry: new occupancy must switch without a stop pulse."""
import copy,json,math
import numpy as np
import pytest
from geometry_msgs.msg import Point,Vector3
from vehicle_state_interface_msgs.msg import LocalPlanCandidates,TrackedObstacle
from morai_navigation.lattice_inspection import inspect_candidates
from morai_navigation.candidate_handoff import line_clearance,ranked_candidates
from test_local_path_executor import executor
from test_distance_candidate_selection import Road,scene,update


def fresh(n):
    stamp=n.get_clock().now().to_msg()
    n.state.header.stamp=stamp;n.objects.header.stamp=stamp
    for obj in n.objects.objects:obj.last_observed_stamp=stamp
    n.on_state(n.state);n.on_objects(n.objects)


def bundle_for(n,indices=(2,4,1),band=2):
    n.candidate_handoff_enabled=True;n.retain_validated_geometry=True
    n.cfg.polyline_local_paths=True;n.validator.road=Road()
    result=inspect_candidates(np.zeros(4),[],n.cfg,n.validator.reference,reference_source='GLOBAL_PATH')
    bundle=LocalPlanCandidates();bundle.header=copy.deepcopy(n.candidate.header);bundle.preferred_band=band
    for index in indices:
        plan=copy.deepcopy(n.candidate);plan.status='FOLLOW_LOCAL'
        for pose,xy,yaw in zip(plan.poses,result['paths'][index]['xy'],result['paths'][index]['yaw']):
            pose.pose.position.x=float(xy[0]);pose.pose.position.y=float(xy[1])
            pose.pose.orientation.z=math.sin(yaw/2);pose.pose.orientation.w=math.cos(yaw/2)
        bundle.plans.append(plan);bundle.indices.append(index)
    return bundle


def block(n,plan,ident=1):
    pose=min(plan.poses,key=lambda p:abs(p.pose.position.x-12.)).pose.position
    obj=TrackedObstacle();obj.id=ident;obj.pose.position=Point(x=pose.x,y=pose.y,z=1.)
    obj.pose.orientation.w=1.;obj.size=Vector3(x=.12,y=.12,z=2.)
    obj.last_observed_stamp=n.objects.header.stamp
    obj.occupied_footprint=[Point(x=pose.x+dx,y=pose.y+dy)for dx,dy in [(-.06,-.06),(.06,-.06),(.06,.06),(-.06,.06)]]
    n.objects.objects.append(obj)


@pytest.mark.parametrize('blocked,expected',[(1,4),(2,1)])
def test_new_occupancy_switches_in_same_tick_without_stop(executor,blocked,expected):
    n=executor;sent=[]
    def capture(msg):n.output.msg=msg;sent.append(msg)
    n.output.publish=capture
    bundle=bundle_for(n);n.on_candidates(bundle);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked
    for i in range(blocked):block(n,bundle.plans[i],i+1)
    fresh(n);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked and n.output.msg.target_speed_mps>0
    status=json.loads(n.status_pub.msg.data)
    assert status['handoff_rejected_reason']=='POLYLINE_OBSTACLE_CONTACT'
    assert status['handoff_selected_index']==expected and status['active_candidate_index']==expected
    assert n.output.msg.obstacle_stamp==n.objects.header.stamp
    assert n.candidate.header.stamp==bundle.header.stamp  # Never forge proposal freshness.
    assert len(sent)==2 and all(m.valid and not m.blocked and m.target_speed_mps>0 for m in sent)
    n.tick();assert n.output.msg.valid and not n.output.msg.blocked


def test_all_candidates_blocked_stops_in_same_tick(executor):
    n=executor;bundle=bundle_for(n);n.on_candidates(bundle)
    for i,plan in enumerate(bundle.plans):block(n,plan,i+1)
    fresh(n);n.tick()
    assert n.output.msg.blocked and not n.output.msg.poses
    assert 'POLYLINE_OBSTACLE_CONTACT' in n.output.msg.status
    assert not any(c['valid'] for c in json.loads(n.status_pub.msg.data)['alternative_checks'])


@pytest.mark.parametrize('fault',['sensor','state','road','entry','stale_offer'])
def test_alternatives_never_bypass_invalid_inputs_or_path(executor,fault):
    n=executor;bundle=bundle_for(n);n.on_candidates(bundle);n.tick();block(n,bundle.plans[0]);fresh(n)
    if fault=='sensor':n.objects.header.stamp.sec-=2
    if fault=='state':n.state.header.stamp.sec-=2
    if fault=='road':n.validator.road=None
    if fault=='entry':n.state.pose.position.y=2.
    if fault=='stale_offer':
        for plan in bundle.plans:plan.header.stamp.sec-=2
    n.tick();assert n.output.msg.blocked and not n.output.msg.valid


@pytest.mark.parametrize('arrival',['bundle_first','primary_first'])
def test_two_topics_and_new_proposals_keep_valid_current_curve(executor,arrival):
    n=executor;bundle=bundle_for(n);n.on_candidates(bundle);n.tick()
    old=n.candidate
    newer=copy.deepcopy(bundle);newer.header.stamp=n.get_clock().now().to_msg()
    for p in newer.plans:p.header=copy.deepcopy(newer.header)
    if arrival=='bundle_first':n.on_candidates(newer);n.on_candidate(newer.plans[0])
    else:n.on_candidate(newer.plans[0]);n.on_candidates(newer)
    fresh(n);n.tick()
    assert n.candidate is old and n.output.msg.valid and not n.output.msg.blocked
    assert n.candidate.header.stamp==bundle.header.stamp


def test_band_change_replaces_valid_old_curve_and_delayed_bundle_cannot_undo_stop(executor):
    n=executor;bundle=bundle_for(n);n.on_candidates(bundle);n.tick();old=n.candidate
    newer=copy.deepcopy(bundle);newer.header.stamp=n.get_clock().now().to_msg();newer.preferred_band=1
    for p in newer.plans:p.header=copy.deepcopy(newer.header)
    n.on_candidates(newer);fresh(n);n.tick();assert n.candidate is not old
    stop=copy.deepcopy(newer.plans[0]);stop.valid=False;stop.blocked=True;stop.status='BLOCKED: USER_STOP'
    n.on_candidate(stop);n.on_candidates(newer);n.tick()
    assert n.candidate is None and n.output.msg.blocked


def test_retention_switches_to_a_longer_window_before_end_braking(executor):
    n=executor;bundle=bundle_for(n,indices=(2,));n.on_candidates(bundle);n.tick();old=n.candidate
    longer=copy.deepcopy(bundle);longer.header.stamp=n.get_clock().now().to_msg()
    proposal=longer.plans[0];proposal.header=copy.deepcopy(longer.header)
    for x in np.arange(35.25,60.01,.25):
        p=copy.deepcopy(proposal.poses[-1]);p.pose.position.x=float(x);proposal.poses.append(p)
    n.on_candidates(longer);assert n.candidate is old
    p=min(old.poses,key=lambda p:abs(p.pose.position.x-28.)).pose
    n.state.pose=copy.deepcopy(p);n.state.twist.linear.x=3.;fresh(n);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked and n.output.msg.target_speed_mps==pytest.approx(3.)
    assert n.candidate is proposal
    assert json.loads(n.status_pub.msg.data)['handoff_rejected_reason']=='FINITE_WINDOW_EXTENSION'


def test_failed_entry_in_new_band_does_not_permanently_hold_the_old_band(executor):
    n=executor;bundle=bundle_for(n,indices=(2,));n.on_candidates(bundle);n.tick();old=n.candidate
    mismatched=copy.deepcopy(bundle);mismatched.header.stamp=n.get_clock().now().to_msg();mismatched.preferred_band=1
    for p in mismatched.plans:
        p.header=copy.deepcopy(mismatched.header)
        for pose in p.poses:pose.pose.position.y+=.7
    n.on_candidates(mismatched);fresh(n);n.tick()
    assert n.last_validated[0] is old and n.output.msg.valid and not n.output.msg.blocked
    matched=copy.deepcopy(bundle);matched.header.stamp=n.get_clock().now().to_msg();matched.preferred_band=1
    for p in matched.plans:p.header=copy.deepcopy(matched.header)
    n.on_candidates(matched);fresh(n);n.tick()
    assert n.candidate is matched.plans[0] and n.output.msg.valid and not n.output.msg.blocked


def test_wrong_route_bundle_and_route_change_cannot_keep_alternates(executor):
    n=executor;bundle=bundle_for(n);bad=copy.deepcopy(bundle);bad.plans[-1].map_id+=1
    n.on_candidates(bad);assert not n.alternatives
    n.on_candidates(bundle);assert n.alternatives
    route=copy.deepcopy(n.route);route.header.stamp.nanosec+=1;n.on_route(route)
    n.on_candidates(bundle);n.tick();assert not n.alternatives and n.output.msg.blocked


def test_committed_executor_keeps_curve_across_distance_bands(executor):
    n=executor;n.retain_avoidance_until_blocked=True
    bundle=bundle_for(n);n.on_candidates(bundle);n.tick();old=n.candidate
    for band in (1,0,-1,1,2):
        newer=copy.deepcopy(bundle);newer.header.stamp=n.get_clock().now().to_msg();newer.preferred_band=band
        for p in newer.plans:p.header=copy.deepcopy(newer.header)
        n.on_candidates(newer);fresh(n);n.tick()
        assert n.candidate is old and n.output.msg.valid and not n.output.msg.blocked


def test_committed_avoidance_yields_to_a_checked_return_proposal(executor):
    n=executor;n.retain_avoidance_until_blocked=True
    bundle=bundle_for(n);n.on_candidates(bundle);n.tick();old=n.candidate
    returning=copy.deepcopy(bundle);returning.header.stamp=n.get_clock().now().to_msg()
    returning.plans=returning.plans[:1];returning.indices=[3];returning.preferred_band=-1
    plan=returning.plans[0];plan.header=copy.deepcopy(returning.header);plan.status='RETURN_GLOBAL'
    plan.poses=copy.deepcopy(n.route.poses[:141])
    n.on_candidates(returning);fresh(n);n.tick()
    assert n.candidate is plan and n.candidate is not old
    assert n.output.msg.valid and not n.output.msg.blocked and n.output.msg.status=='RETURN_GLOBAL'


def test_all_lateral_offers_allow_two_blocked_inner_paths_to_switch_directly_outward(executor):
    n=executor;n.retain_avoidance_until_blocked=True
    bundle=bundle_for(n,indices=(2,4,1,5,0,6));n.on_candidates(bundle);n.tick()
    block(n,bundle.plans[0],1);block(n,bundle.plans[2],2);fresh(n);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked
    assert json.loads(n.status_pub.msg.data)['handoff_selected_index']==0


@pytest.mark.parametrize('wide_available',[False,True])
def test_narrowing_line_switches_before_contact_only_if_a_wider_entry_is_valid(executor,wide_available):
    n=executor;n.retain_avoidance_until_blocked=True;n.switch_clearance=.15;n.replacement_clearance=.30
    bundle=bundle_for(n,indices=(2,4,1,0) if wide_available else (2,));n.on_candidates(bundle);n.tick();old=n.candidate
    block(n,bundle.plans[0]);obj=n.objects.objects[0];obj.pose.position.y+=.18
    for point in obj.occupied_footprint:point.y+=.18
    fresh(n);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked and n.output.msg.target_speed_mps>0
    status=json.loads(n.status_pub.msg.data)
    assert status['handoff_rejected_reason']=='NARROWING_LINE_CLEARANCE'
    if wide_available:
        assert status['handoff_selected_index']==1 and n.candidate is not old
        chosen=n.candidate;n.tick();assert n.candidate is chosen and not n.output.msg.blocked
    else:assert n.candidate is old


def test_planner_can_prepare_every_other_lateral_candidate():
    from morai_navigation.lattice_route_planner import LatticeRoutePlanner
    from types import SimpleNamespace
    core=scene();result,out=update(core,3.)
    planner=SimpleNamespace(candidate_handoff_enabled=True,candidate_bundle_size=7,cfg=core.cfg,selector=core,
        apply_tracking_speed_profile=lambda proposal:None)
    alternatives=LatticeRoutePlanner.checked_alternatives(planner,result,out,np.zeros(4),[])
    assert len(alternatives)==5
    assert {index for index,_ in alternatives}=={0,1,2,4,5,6}-{result['selected_index']}
    result['distance_candidate_selection']['active']=False
    alternatives=LatticeRoutePlanner.checked_alternatives(planner,result,out,np.zeros(4),[])
    assert len(alternatives)==5


@pytest.mark.parametrize('reason',['USER_STOP','FINISHED'])
def test_stop_bundle_is_effective_without_the_compatibility_topic(executor,reason):
    n=executor;bundle=bundle_for(n);n.on_candidates(bundle);n.tick()
    stop=copy.deepcopy(bundle);stop.header.stamp=n.get_clock().now().to_msg()
    stop.plans=stop.plans[:1];stop.indices=[-1];stop.preferred_band=-1
    stop.plans[0].header=copy.deepcopy(stop.header);stop.plans[0].valid=False;stop.plans[0].blocked=True
    stop.plans[0].status=reason if reason=='FINISHED' else 'BLOCKED: '+reason
    n.on_candidates(stop);n.tick()
    assert n.candidate is None and n.output.msg.blocked
    assert reason in n.output.msg.status


def test_planner_generates_two_independently_checked_displayed_alternatives():
    from morai_navigation.lattice_route_planner import LatticeRoutePlanner
    from types import SimpleNamespace
    core=scene();result,out=update(core,3.)
    planner=SimpleNamespace(candidate_handoff_enabled=True,cfg=core.cfg,selector=core,
        apply_tracking_speed_profile=lambda proposal:None)
    alternatives=LatticeRoutePlanner.checked_alternatives(planner,result,out,np.zeros(4),[])
    assert len(alternatives)==2
    for index,proposal in alternatives:
        assert index!=result['selected_index']
        assert core.validate(proposal['path'],np.zeros(4),[])[0]
        np.testing.assert_array_equal(proposal['path']['xy'],result['paths'][index]['xy'])


def test_clearance_ranks_noncontact_lines_without_disqualifying_narrow_passage():
    obj=dict(polygon=np.array([[5.,0.],[6.,0.],[6.,1.],[5.,1.]]))
    paths=[dict(index=i,offset_m=float(i),xy=np.array([[0.,y],[10.,y]]))for i,y in [(0,-.05),(1,-.2)]]
    assert line_clearance(paths[0]['xy'],[obj])==pytest.approx(.05)
    assert line_clearance(paths[1]['xy'],[obj])==pytest.approx(.2)
    assert [p['index'] for p in ranked_candidates(paths,0.,[obj],.15)]==[1,0]
    assert ranked_candidates(paths[:1],0.,[obj],.15)==paths[:1]


def test_full_planner_bundle_serializes_and_executor_switches_before_next_search(executor):
    from rclpy.serialization import serialize_message,deserialize_message
    from morai_navigation.lattice_route_planner import LatticeRoutePlanner
    from test_local_path_executor import Capture
    n=executor;planner=LatticeRoutePlanner()
    try:
        planner.output=Capture();planner.candidates_pub=Capture();planner.control_occupancy=Capture()
        planner.candidate_handoff_enabled=True;planner.guard_preview_enabled=False
        planner.cfg.polyline_local_paths=True;planner.cfg.distance_candidate_selection_enabled=True
        planner.cfg.distance_candidate_hysteresis_m=.2;planner.cfg.candidate_preferred_clearance_m=.15
        planner.map_rows=[dict(idx='a',points=[[-20.,0.,0.],[200.,0.,0.]],width_start=3.5,width_end=3.5,
            can_move_left_lane=True,left_lane_change_dst_link_idx='b',can_move_right_lane=True,right_lane_change_dst_link_idx='c'),
            *[dict(idx=ident,points=[[-20.,y,0.],[200.,y,0.]],width_start=3.5,width_end=3.5)
                for ident,y in [('b',3.5),('c',-3.5)]]]
        planner.on_route(copy.deepcopy(n.route));fresh(n);planner.on_state(copy.deepcopy(n.state))
        objects=copy.deepcopy(n.objects)
        obj=TrackedObstacle();obj.id=50;obj.pose.position=Point(x=8.5,z=1.);obj.pose.orientation.w=1.
        obj.size=Vector3(x=2.,y=.15,z=1.5);obj.last_observed_stamp=objects.header.stamp
        obj.occupied_footprint=[Point(x=x,y=y)for x,y in [(7.5,-.075),(9.5,-.075),(9.5,.075),(7.5,.075)]]
        objects.objects=[obj];planner.on_obstacles(objects);planner.tick()
        bundle=deserialize_message(serialize_message(planner.candidates_pub.msg),LocalPlanCandidates)
        assert len(bundle.plans)==3 and bundle.preferred_band==2
        assert list(bundle.indices)==planner.last_report['stage2_selection']['execution_candidate_indices']
        n.candidate_handoff_enabled=True;n.retain_validated_geometry=True;n.cfg.polyline_local_paths=True
        n.validator.road=Road();n.on_objects(objects);n.on_candidates(bundle);n.on_candidate(planner.output.msg)
        fresh(n);n.tick();assert n.output.msg.valid and not n.output.msg.blocked
        block(n,bundle.plans[0],51);fresh(n);n.tick()
        assert n.output.msg.valid and not n.output.msg.blocked and n.output.msg.target_speed_mps>0
        assert json.loads(n.status_pub.msg.data)['handoff_selected_index'] in bundle.indices[1:]
    finally:planner.destroy_node()
