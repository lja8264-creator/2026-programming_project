"""Reproducible evidence checks for a frozen MORAI trial candidate; no actuation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .geometry import rotation


def verify_snapshot(deployment):
    root=Path(deployment);manifest=json.loads((root/'manifest.json').read_text())
    required={'model.zip','vecnormalize.pkl','config.yaml','metadata.json'}
    if set(manifest['files'])!=required:raise ValueError('Incomplete deployment manifest')
    for name,digest in manifest['files'].items():
        if hashlib.sha256((root/'policy'/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Frozen deployment file changed: '+name)
    return manifest


def compare_paint(config,snapshot):
    from .rviz_layout import read_paint
    layout=config['layout'];lines=read_paint(snapshot)
    live=(np.array([x['points'] for x in lines])-layout['world_origin'])@rotation(layout['world_yaw'])
    expected=np.array([x['points'] for x in layout['paint_lines']])
    if not len(expected):raise ValueError('No saved map paint')
    same=np.linalg.norm(live[:,None]-expected[None],axis=-1).max(-1)
    flipped=np.linalg.norm(live[:,None]-expected[None,:,::-1],axis=-1).max(-1)
    distance=np.minimum(same,flipped)
    for i,a in enumerate(lines):
        for j,b in enumerate(layout['paint_lines']):
            if a['kind']!=b['kind'] or abs(a['width']-b['width'])>1e-6:distance[i,j]=1e9
    error=max(float(distance.min(0).max()),float(distance.min(1).max()))
    # A bijection avoids accepting duplicate lines in place of missing lines.
    indices=distance.argmin(1)
    return dict(geometry_matches=len(live)==len(expected) and len(set(indices.tolist()))==len(expected) and error<1e-5,
        live_segments=len(live),saved_segments=len(expected),maximum_endpoint_error_m=error,
        world_origin=layout['world_origin'],world_yaw=layout['world_yaw'],
        scope='Static RViz map identity only; physical scene, pose reference, and clearance remain separate')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('deployment','paint','shadow','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--approach',help='Optional offline connected approach validation report')
    a=p.parse_args();manifest=verify_snapshot(a.deployment)
    from .env import load_config
    from .learning import write_json
    c=load_config(Path(a.deployment)/'policy/config.yaml')
    paint=compare_paint(c,json.loads(Path(a.paint).read_text()))
    shadow=json.loads(Path(a.shadow).read_text())
    result=dict(active_ready=False,command_transmission=False,source=manifest['source'],frozen_files_verified=True,
        map_check=paint,live_shadow=shadow,
        remaining=['Physical pose reference and scene alignment not certified',
                   'Live free space / obstacle / collision input not commissioned',
                   'Front approach and handoff not revalidated with the measured-response model',
                   'Active parking driver not commissioned; road bridge is forward-only'])
    if a.approach:
        approach=json.loads(Path(a.approach).read_text())
        if approach['rear_identity']['model_sha256']!=manifest['files']['model.zip'] or approach['rear_identity']['norm_sha256']!=manifest['files']['vecnormalize.pkl']:
            raise ValueError('Approach report used a different frozen rear policy')
        for key,digest in approach['input_sha256'].items():
            if hashlib.sha256(Path(approach['spec'][key]).read_bytes()).hexdigest()!=digest:raise ValueError('Approach input changed: '+key)
        result['offline_approach_check']=dict(aggregate=approach['aggregate'],handoffs=approach['handoffs'],scope=approach['scope'])
        if approach['aggregate']['clean_success_rate']==1. and approach['handoffs']==approach['aggregate']['attempts']:
            result['remaining'][2]='Limited known-path approach checked in response surrogate; live start outside its coverage and actual MORAI connection unvalidated'
    write_json(a.output,result);print(json.dumps(dict(active_ready=False,map_check=paint,input_blockers=shadow.get('input_blocker_counts',{})),indent=2))


if __name__=='__main__':main()
