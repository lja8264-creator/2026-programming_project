"""Do not lose a fitted road tracking reserve between coarse and dense grids."""
import json
from pathlib import Path
import numpy as np
from morai_navigation.lattice_core import projection,vehicle_samples
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.turn_connector import fit_turn,TurnSettings


def test_recorded_roundabout_exit_retains_buffer_after_dense_resampling():
    root=Path(__file__).parents[1]
    data=json.loads((root/'tests/fixtures/roundabout_exit_buffer.json').read_text())
    ref=np.array(data['reference']);pose=np.array(data['pose']);cfg=InspectionConfig()
    road=LatticeRoad(json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text()),data['link_ids'])
    settings=TurnSettings(road_buffer_m=.15,max_solve_s=5.)
    fitted=fit_turn(ref,pose,road,cfg,projection(ref,pose)[0],35.,settings)
    assert fitted is not None
    points=vehicle_samples(fitted['xy'],fitted['yaw'],cfg,0.)
    assert road.contains(points,fitted['yaw'])
    assert road.clearance(points,fitted['yaw']).min()>=settings.road_buffer_m-.001
    # Moving the entire checked curve outside the pavement is still rejected.
    assert not road.contains(points+np.array([100.,0.]),fitted['yaw'])
