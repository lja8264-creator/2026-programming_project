import numpy as np
import pytest
from builtin_interfaces.msg import Time

from morai_common.occupancy import decode_occupancy
from morai_common.safety import VehicleEnvelope, braking_envelope
from morai_navigation.planning_occupancy import occupancy_message
from morai_navigation.scan_motion import ScanMotion


def vehicle(position):
    return dict(center=np.array([position, 0., 1.]), size=np.array([4., 1.8, 1.5]),
                yaw=0., velocity=np.zeros(2), extra_padding=.15)


def test_scan_history_uses_distinct_frames_and_serializes_at_scan_time():
    tracker = ScanMotion()
    for index in range(6):
        current = vehicle(20. + index * 2.8)
        for _ in range(2):
            detection = current.copy()
            tracker.update([detection], 10. + index * .1, .1, 1)
        if index < 3:
            assert not detection['velocity'].any()
    msg = occupancy_message([detection], Time(sec=10, nanosec=500000000), 'map', 1, 10.6)
    assert msg.objects[0].pose.position.x == pytest.approx(34.)
    decoded, _ = decode_occupancy(msg, 10.6, 'map', 1)
    assert decoded[0]['fresh_vehicle_motion']
    assert decoded[0]['center'][0] == pytest.approx(36.8)
    assert decoded[0]['velocity'][0] == pytest.approx(28.)
    for stamp, map_id in [(10.6, 2), (10.4, 2), (11., 2)]:
        detection = vehicle(37.)
        tracker.update([detection], stamp, .1, map_id)
        assert not detection['velocity'].any()


def test_missed_scan_preserves_observation_time_and_expires():
    tracker = ScanMotion()
    for index in range(6):
        tracker.update([vehicle(20. + index * 2.8)], 10. + index * .1, .05, 1)
    missing = []
    tracker.update(missing, 10.6, .05, 1)
    assert len(missing) == 1 and missing[0]['coasting']
    assert missing[0]['last_observed'] == 10.5
    assert missing[0]['center'][0] == pytest.approx(38.2)
    expired = []
    tracker.update(expired, 10.8, .05, 1)
    assert not expired


@pytest.mark.parametrize('ambiguous', [False, True])
def test_static_and_ambiguous_tracks_stay_unverified(ambiguous):
    tracker = ScanMotion()
    for index in range(6):
        objects = [vehicle(20.)]
        if ambiguous:
            objects.append(vehicle(20. + index * 2.8))
        tracker.update(objects, 10. + index * .1, .05, 1)
        assert not objects[0]['velocity'].any()


@pytest.mark.parametrize('distance, velocity, verified, emergency', [
    (34., 30., True, False), (34., 30., False, True),
    (12., 30., True, True), (34., 18., True, True), (34., 0., False, True),
    (34., 22., True, True)])
def test_highway_receding_lead_still_has_a_braking_limit(distance, velocity, verified, emergency):
    lead = vehicle(distance)
    lead.update(velocity=np.array([velocity, 0.]), fresh_vehicle_motion=verified,
                velocity_uncertainty=1.5, polygon=np.array([[-2., -1.], [2., -1.],
                [2., 1.], [-2., 1.]]) + [distance, 0.])
    result = braking_envelope([0., 0., 0., 20.], [lead],
                              VehicleEnvelope(highway_motion=True, continuous_polygon_sweep=True),
                              27., sensor_age=.1, deceleration=3.8)
    assert result['emergency'] is emergency
