"""Read-only map/body evaluation of measured MORAI trial ticks; no ROS/UDP."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .env import ParkingEnv
from .model import State,footprint
from .geometry import contained
from .learning import write_json


def evaluate(trial,trajectory):
    root=Path(trial);record=json.loads(Path(trajectory).read_text())
    events=[json.loads(line) for line in (root/'events.jsonl').open()]
    ticks=[e for e in events if e['kind']=='tick'];summary=json.loads((root/'summary.json').read_text())
    if not ticks:raise ValueError('No measured trial ticks')
    env=ParkingEnv(record['config']);env.reset(seed=record['seed'],options=record['options'])
    from shapely.geometry import Polygon
    line_ids=set();gear_changes=0;last_gear=None;line_ticks=0
    try:
        for e in ticks:
            state=e['observed']['training_state'];env.state=State(**state)
            ids=env.paint.contact_ids(footprint(env.state,env.c));line_ids.update(ids);line_ticks+=bool(ids)
            gear=e['observed']['wire_gear']
            if gear in (2,4):
                if last_gear is not None and gear!=last_gear:gear_changes+=1
                last_gear=gear
        position,angle=env.errors();body=footprint(env.state,env.c)
        clearance=float(Polygon(env.bay['polygon']).boundary.distance(Polygon(body)))
        margin=env.sim['containment_margin']+env.bay.get('boundary_line_width',0.)/2
        success_ticks=[e for e in ticks if e['phase']=='success' and e['handed_off']]
        stopped_success=[]
        for e in ticks:
            env.state=State(**e['observed']['training_state'])
            if env.success_geometry():stopped_success.append(e['monotonic_s'])
            else:stopped_success=[]
        held=stopped_success[-1]-stopped_success[0] if len(stopped_success)>1 else 0.
        verified=(summary['result']=='success' and summary.get('active_requested')
                  and summary.get('command_transmission') and summary.get('park_acknowledged')
                  and bool(success_ticks) and env.success_geometry() and held>=env.sim['success_hold'])
        return dict(scope='One measured MORAI trial; map/body criterion, not engine collision or camera-perception certification',
            actual_parking_criteria_met=verified,target_id=env.bay['id'],position_error_m=position,
            angle_error_rad=angle,angle_error_deg=math.degrees(angle),final_speed_mps=env.state.speed,
            entire_body_in_bay=contained(body,env.bay,margin),minimum_body_to_boundary_m=clearance,
            required_body_to_boundary_margin_m=margin,stopped_success_hold_observed_s=held,
            measured_tick_span_s=ticks[-1]['monotonic_s']-ticks[0]['monotonic_s'],gear_direction_changes=gear_changes,
            neural_rear_handoff=summary['handed_off'],park_acknowledged=summary['park_acknowledged'],
            sampled_paint_contact_ticks=line_ticks,sampled_paint_contact_ids=sorted(line_ids),
            paint_caveat='Measured tick footprints only; no continuous MORAI engine contact API is available',
            engine_collision_status='UNVERIFIED',camera_input_used=False,
            final_world_pose=ticks[-1]['observed']['world_pose'],vehicle_commands_sent=False,
            evidence_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [root/'events.jsonl',root/'summary.json',Path(trajectory)]})
    finally:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['trial','trajectory','output']:p.add_argument('--'+k,required=True)
    a=p.parse_args();out=Path(a.output)
    if out.exists():raise ValueError('Preserve reports: use a new output')
    result=evaluate(a.trial,a.trajectory);write_json(out,result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
