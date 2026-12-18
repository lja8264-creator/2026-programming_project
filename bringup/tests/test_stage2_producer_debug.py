"""Execution output survives empty advisory slots; original colors stay auditable."""
import json
import morai_navigation.lattice_inspector as inspection
from test_preview_latest_inputs import node,add_wall


def test_empty_advisory_slots_keep_checked_global_output_and_separate_active_path(monkeypatch,node):
    n,*_=node;original=inspection.inspect_candidates
    def empty(*args,**kwargs):
        result=original(*args,**kwargs);result['paths']=[];result['selected_index']=None
        return result
    monkeypatch.setattr(inspection,'inspect_candidates',empty)
    n.tick()
    assert n.output.message.valid and not n.output.message.blocked
    assert len(n.output.message.poses)>3 and n.output.message.target_speed_mps==30/3.6
    trace=n.last_report['stage2_selection']
    assert trace['tracking_path']=='GLOBAL' and trace['selected_index'] is None
    assert trace['advisory_candidates']==[] and not trace['planner_stop_requested']


def test_advisory_counts_precede_execution_overlay_and_do_not_stop_safe_global(monkeypatch,node):
    n,*_=node;original=inspection.inspect_candidates
    def stale_flags(*args,**kwargs):
        result=original(*args,**kwargs)
        for index in (0,1,3):
            result['paths'][index].update(state='RED',obstacle_blocked=True,blocking_obstacle_ids=[999],
                body_sweep_blocked=True,body_sweep_blocking_ids=[999])
        return result
    monkeypatch.setattr(inspection,'inspect_candidates',stale_flags)
    n.tick()
    assert n.output.message.valid and not n.output.message.blocked
    trace=n.last_report['stage2_selection']
    assert trace['advisory_red_count']==3 and n.last_report['red_count']==0
    # Stale full-body flags without actual line/outline contact no longer
    # paint the visible candidates red. Preserve them as planning diagnostics.
    for index in (0,1):
        item=n.last_report['candidates'][index]
        assert item['state']=='YELLOW' and item['classification_state']=='RED'
        assert item['full_body_obstacle_blocked']
        assert item['full_body_blocking_obstacle_ids']==[999]
        assert not item['blocking_obstacle_ids']
    assert trace['tracking_path']=='GLOBAL' and not trace['global_path_safety']['blocked']
    assert trace['target_speed_mps']==30/3.6 and not trace['planner_stop_requested']
    assert trace['fsm_stop_input'] is None
    safety=trace['global_path_safety']
    assert safety['input_obstacle_stamp_s']<=trace['obstacle_stamp_s']


def test_actual_blocked_path_reports_planner_request_source_without_claiming_final_udp(node):
    n,state,objects,_=node;add_wall(objects);n.on_obstacles(objects);n.tick()
    assert n.output.message.blocked
    trace=n.last_report['stage2_selection']
    assert trace['planner_stop_requested'] and trace['planner_stop_source']=='lattice_route_planner'
    assert trace['target_speed_mps']==0. and trace['global_path_safety']['blocked']
