"""Keep the MORAI-specific launcher consistent with its loaded sensor preset."""
import json
import shlex
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]


def test_lidar_mount_translation_matches_camera_preset_loaded_by_user():
    # Loading a camera preset also loads its lidar settings. A previously
    # hardcoded 1.38m TF disagreed with the preset's 1.535m sensor height.
    preset=json.loads((ROOT/'config/parking_sensor_low_latency.json').read_text())
    lidar=next(s for s in preset['Lidar3DList'] if s['m_SensorUniqueID']==2)
    arguments=dict(token.split(':=',1) for token in shlex.split(
        (ROOT/'run_lattice_follow.sh').read_text(),comments=True) if ':=' in token)
    for axis in ('x','y','z'):
        assert float(arguments['lidar_sensor_'+axis])==pytest.approx(float(lidar['pos'][axis]),abs=1e-12)
