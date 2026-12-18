"""Latency evidence must match exact scans and preserve original timestamps."""
import importlib.util
from pathlib import Path


path = Path(__file__).resolve().parents[1] / 'tools/record_smooth_latency.py'
spec = importlib.util.spec_from_file_location('record_smooth_latency', path)
recorder = importlib.util.module_from_spec(spec); spec.loader.exec_module(recorder)


def test_scan_matching_uses_exact_original_stamp_and_first_receipt():
    history = recorder.LatencyHistory()
    history.receive('cloud', 10**9, 10., 1.05)
    history.receive('cloud', 2 * 10**9, 10.1, 2.05)
    history.receive('cloud', 10**9, 10.2, 2.1)
    detector = history.receive('detector', 10**9, 10.3, 2.2, dict(valid=True))
    assert detector['stamp_ns'] == 10**9
    assert abs(detector['matched_upstream_receive_delay_s']['cloud'] - .3) < 1e-8
    assert abs(detector['stamp_age_s'] - 1.2) < 1e-8
    unmatched = history.receive('canonical', 3 * 10**9, 10.4, 3.1)
    assert not unmatched['matched_upstream_receive_delay_s']


def test_snapshot_separates_scan_age_from_local_receive_gap_and_bounds_cache():
    history = recorder.LatencyHistory(limit=2)
    for index in range(1, 4):history.receive('canonical', index * 10**9, 10. + index, float(index))
    assert len(history.first_received['canonical']) == 2
    snapshot = history.snapshot(13.2, 3.6)['canonical']
    assert abs(snapshot['receive_age_s'] - .2) < 1e-8
    assert abs(snapshot['stamp_age_s'] - .6) < 1e-8
    assert history.summary()['canonical']['messages'] == 3


def test_diagnostic_conversion_keeps_nonfinite_values_json_safe():
    assert recorder.diagnostic_value('None') is None
    assert recorder.diagnostic_value('True') is True
    assert recorder.diagnostic_value('125.5') == 125.5
    assert recorder.diagnostic_value('inf') == 'inf'


def test_ros_diagnostic_char_level_accepts_actual_byte_binding():
    assert recorder.diagnostic_level(b'\x00') == 0
    assert recorder.diagnostic_level(b'\x01') == 1
    assert recorder.diagnostic_level(bytearray([2])) == 2
    assert recorder.diagnostic_level(0) == 0


def test_invalid_heartbeat_does_not_improve_valid_delivery_measurement():
    history=recorder.LatencyHistory()
    history.receive('current',10**9,10.,1.2,dict(valid=True))
    history.receive('current',2*10**9,10.1,2.001,dict(valid=False))
    history.receive('current',2*10**9,10.2,2.2,dict(valid=True))
    history.receive('current',3*10**9,10.4,3.25,dict(valid=True))
    metrics=history.summary()['current']['metrics']
    assert metrics['valid_stamp_age_s']['min']>.19
    assert metrics['invalid_stamp_age_s']['max']<.01
    assert .19<metrics['valid_scan_receive_gap_s']['min']<=metrics['valid_scan_receive_gap_s']['max']<.21
