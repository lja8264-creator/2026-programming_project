#!/usr/bin/env python3
"""Fit pixel->vehicle-ground calibration using measured, held-out points."""
import argparse
import json
from pathlib import Path
from morai_camera.parking_mission_core import fit_camera_calibration

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--sensor-file',required=True)
parser.add_argument('--measurements',required=True,help='JSON camera, fit_pixels/vehicle, validation_pixels/vehicle, ground_plane')
parser.add_argument('--output',default='~/.ros/morai_parking/camera_calibration.json')
args=parser.parse_args();data=json.loads(Path(args.measurements).read_text())
result=fit_camera_calibration(args.sensor_file,data['camera'],data['fit_pixels'],data['fit_vehicle'],
                              data['validation_pixels'],data['validation_vehicle'],data['ground_plane'])
output=Path(args.output).expanduser();output.parent.mkdir(parents=True,exist_ok=True)
if output.exists():
    previous=json.loads(output.read_text())
    if previous['sensor_sha256']==result['sensor_sha256']:
        previous['cameras'].update(result['cameras']);result=previous
temporary=output.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2));temporary.replace(output)
print(f'Validated calibration saved: {output}')
