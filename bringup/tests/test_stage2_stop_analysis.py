"""Offline diagnostics must preserve unknown authority and source timestamps."""
import importlib.util
import json
from pathlib import Path


spec=importlib.util.spec_from_file_location('stage2_stop_analysis',Path(__file__).resolve().parents[1]/'tools/analyze_stage2_stops.py')
analysis=importlib.util.module_from_spec(spec);spec.loader.exec_module(analysis)


def test_side_red_count_and_later_fresh_raw_cannot_become_stop_cause(tmp_path):
    snapshot=tmp_path/'stop.json'
    snapshot.write_text(json.dumps(dict(wall=10.6,messages=dict(
        decision=dict(execution_state='FOLLOW_GLOBAL',candidates=[dict(state='RED'),dict(state='RED'),dict(state='YELLOW')]),
        controller=dict(message='BLOCKED: Canonical obstacle input stale'),
        raw=dict(header=dict(stamp=dict(sec=10,nanosec=300000000)),valid=True),
        plan=dict(header=dict(stamp=dict(sec=10,nanosec=550000000)),obstacle_stamp=dict(sec=0,nanosec=0),valid=False)))))
    report=analysis.snapshot_report(snapshot)
    assert report['candidate_counts']==dict(RED=2,YELLOW=1)
    assert report['source_ages_at_snapshot_s']['raw']['header_age_s']<.31
    assert report['source_ages_at_snapshot_s']['plan']['obstacle_age_s'] is None
    assert report['global_path_safety'] is None
    assert report['traffic_pedestrian_stopline_fsm_stop'] is None and report['actual_brake_command'] is None


def test_stop_chain_preserves_node_and_order_without_inventing_a_lattice_stop(tmp_path):
    path=tmp_path/'live.log';path.write_text(
        '[bridge] [WARN] [10.100] [vehicle_command_bridge]: Independent safety stop: Canonical obstacle input stale\n'
        '[tracker] [WARN] [10.142] [path_tracker]: Driving stopped: BLOCKED: Canonical obstacle input stale\n')
    rows=analysis.logged_stops(path)
    assert [row['node'] for row in rows]==['vehicle_command_bridge','path_tracker']
    assert rows[1]['wall']-rows[0]['wall']<.043


def test_latency_analysis_uses_exact_recorded_upstream_delay_only(tmp_path):
    path=tmp_path/'latency.jsonl';path.write_text(json.dumps(dict(kind='receive',topic='canonical',
        stamp_age_s=.6,receive_gap_s=.2,matched_upstream_receive_delay_s=dict(detector=.3)))+'\n')
    result=analysis.latency_report(path)['timings']
    assert result['canonical.matched_detector_delay_s']['median']==.3
    assert 'canonical.matched_cloud_delay_s' not in result
