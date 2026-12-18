"""Recorded corner: change checked geometry when pursuit preview rejects it."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from morai_common.occupancy import decode_occupancy, stamp_seconds
from morai_common.safety import VehicleEnvelope
from morai_navigation.guard_speed_preview import GuardPreviewSettings, guard_speed_preview
from morai_navigation.lattice_core import projection
from morai_navigation.lattice_inspection import InspectionConfig, inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.pursuit_geometry import PurePursuitSettings
from morai_navigation.turn_connector import fit_turn
from test_async_turn_fit import ControlledExecutor


def attrs(value):
    if isinstance(value, dict):return SimpleNamespace(**{k:attrs(v) for k,v in value.items()})
    if isinstance(value, list):return [attrs(v) for v in value]
    return value


def test_guard_block_requests_checked_curve_even_when_global_shape_is_valid():
    root=Path(__file__).resolve().parents[1]
    data=json.loads((root/'tests/fixtures/controller_guard_corner.json').read_text())
    reference=np.array(data['reference']);pose=np.array(data['pose'])
    message=attrs(data['occupancy'])
    objects,key=decode_occupancy(message,stamp_seconds(message.header.stamp)+.2,'mgeo_local',1)
    road=LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()),data['link_ids'])
    cfg=InspectionConfig(continuous_polygon_sweep=True)
    worker=ControlledExecutor()
    selector=LocalRouteSelector(reference,road,cfg,turn_executor=worker)
    station=projection(reference,pose)[0]
    raw=selector.global_window(station,35.)
    assert selector.validate(raw,pose,objects)[0]
    settings=GuardPreviewSettings(near_samples_m=(.5,3.),planning_deceleration_mps2=1.)
    pursuit=PurePursuitSettings(curvature_lookahead=True,turn_preview_angle=.35,
        minimum_lookahead=1.5,acceleration_mps2=2.,steering_rate_per_second=2.,
        lookahead_time_s=.55,maximum_lookahead_m=12.)
    def preview(path):
        return guard_speed_preview(path['xy'],path['yaw'],pose,objects,
            VehicleEnvelope(continuous_polygon_sweep=True),4.2,.5,settings,
            pursuit_settings=pursuit,commanded_curvature=data['commanded_curvature'])['speed_limit_mps']
    assert preview(raw)==0.
    assert selector.request_controller_curve()
    def update(now,obstacles=objects):
        result=inspect_candidates(pose,obstacles,cfg,reference,reference_source='GLOBAL_PATH')
        return selector.update(result,pose,obstacles,now,key)
    update(0.)
    assert len(worker.futures)==1
    fitted=fit_turn(reference,pose,road,cfg,station,35.,selector.turn_settings)
    assert fitted is not None
    worker.futures[0].set_result(fitted)
    selected=update(.2)['path']
    assert selected is not None and selected.get('turn_connector') is not None
    assert selector.validate(selected,pose,objects)[0]
    assert preview(selected)>1.
    # A new occupied current body cannot be granted a recovery path.
    collision=dict(center=np.r_[pose[:2],1.],size=np.array([2.,2.,2.]),yaw=pose[2],id=999)
    blocked=update(.4,objects+[collision])
    assert blocked['path'] is None
