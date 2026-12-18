"""Real route: boundary rejection must trigger a constrained replacement fit."""
import json
from pathlib import Path
import numpy as np
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.turn_connector import fit_turn
from morai_navigation.lattice_core import projection
from test_async_turn_fit import ControlledExecutor


def test_boundary_rejected_global_window_requests_and_checks_replacement():
    root=Path(__file__).resolve().parents[1]
    data=json.loads((root/'tests/fixtures/road_window_stop.json').read_text())
    ref=np.array(data['reference']);pose=np.array(data['pose'])
    road=LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()),data['link_ids'])
    cfg=InspectionConfig(horizon=35.,front=3.5,rear=1.2,half_width=1.05)
    executor=ControlledExecutor();selector=LocalRouteSelector(ref,road,cfg,turn_executor=executor)
    station=projection(ref,pose)[0]
    assert selector.validate(selector.global_window(station,35.),pose,[])==(False,'OUTSIDE_MAPPED_ROAD')
    def update(now,objects=()):
        result=inspect_candidates(pose,objects,cfg,ref,reference_source='GLOBAL_PATH')
        return selector.update(result,pose,objects,now,int(now*100))
    update(0.)
    assert len(executor.calls)==1,'A boundary failure must not wait forever on its old finite prefix'
    fitted=fit_turn(ref,pose,road,cfg,station,35.,selector.turn_settings)
    assert fitted is not None
    executor.futures[0].set_result(fitted)
    result=update(.2);path=result['path']
    assert path is not None and path.get('turn_connector') is not None
    assert selector.validate(path,pose,[])[0]
    assert path['end_station']>station+30.
    assert result['speed_mps']>0.
    assert not path.get('window_limited')
    # Geometry computed with empty occupancy grants no collision exemption.
    wall=dict(id=999,center=np.r_[pose[:2],1.],size=np.array([3.,3.,2.]),yaw=pose[2])
    assert update(.4,[wall])['path'] is None
