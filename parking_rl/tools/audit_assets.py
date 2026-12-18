#!/usr/bin/env python3
"""Record disk calibration/map provenance without claiming live simulator readback."""
import hashlib
import json
from pathlib import Path
import numpy as np
from parking_rl.learning import write_json


def main():
    root=Path(__file__).resolve().parents[2]
    auto=json.loads((root/'config/auto_parking.json').read_text());path=Path(auto['sensor_file'])
    sensor=json.loads(path.read_text());cameras=[]
    saved=json.loads((root/'config/parking_cameras.json').read_text())
    for row in sensor['cameraList']:
        cc=row['cc'];prior=next((c for c in saved['cameras'] if c['id']==row['m_SensorUniqueID']),None)
        cameras.append(dict(id=row['m_SensorUniqueID'],position=row['pos'],rotation=row['rot'],
                intrinsic=[[cc['focalLengthpixel'],0,cc['principalPoint']['x']],[0,cc['focalLengthpixel'],cc['principalPoint']['y']],[0,0,1]],
                resolution=[cc['cameraResWidth'],cc['cameraResHeight']],distortion=cc.get('lensDistortion'),
                period=cc['sensorPeriod'],differs_from_parking_cameras_json=prior is not None and
                (prior['position']!=row['pos'] or prior['rotation']!=row['rot'])))
    spaces=json.loads((root/'src/morai_navigation/maps/katri/parking_space_set.json').read_text())
    points=np.concatenate([np.array(s['points']) for s in spaces])
    report=dict(sensor_file=str(path),sensor_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                sensor_scope='CURRENT_DISK_FILE_NOT_VERIFIED_LIVE_READBACK',cameras=cameras,
                example_camera_ground_plane=auto['camera_reference_ground_plane'],
                bay_count=len(spaces),map_bounds_min=points.min(0).tolist(),map_bounds_max=points.max(0).tolist(),
                first_bay_edge_lengths=np.linalg.norm(np.diff(np.array(spaces[0]['points']),axis=0),axis=1).tolist(),
                static_obstacles_imported=False)
    write_json(root/'rear_parking/reports/asset_audit.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
