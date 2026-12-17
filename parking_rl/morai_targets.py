"""Bay-specific finite policy checks for MORAI; no ROS or vehicle commands."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import yaml
from .env import load_config
from .learning import write_json
from .morai_commission import verify_snapshot
from .morai_handoff_region import run as measure_grid

DEFAULT_SPEC='rear_parking/reports/morai_commissioning_v2/target_01_grid_003/connection_spec.yaml'
DEFAULT_CATALOG='rear_parking/reports/morai_multibay_v1/catalog/catalog.json'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_spec(path):
    spec=yaml.safe_load(Path(path).read_text());verify_snapshot(Path(spec['rear_model']).parent)
    bank=json.loads(Path(spec['bank']).read_text());grid=json.loads(Path(spec['handoff_grid']).read_text())
    if (not bank.get('certificate',{}).get('accepted') or not grid.get('accepted')
        or grid.get('clean_successes')!=54 or grid.get('attempts')!=54 or len(grid.get('cases',[]))!=54
        or any(r.get('reason')!='success' or r.get('lines')!=0 for r in grid['cases'])
        or grid.get('source_bank_sha256')!=digest(spec['bank']) or grid.get('scene_sha256')!=digest(spec['scene_config'])
        or grid.get('speed_cap_mps')!=spec.get('speed_cap_mps') or bank.get('rear_identity')!=grid.get('rear_identity')):
        raise ValueError('Bay policy evidence invalid or changed')
    expected=dict(bundle=str(Path(spec['rear_model']).resolve()),model_sha256=digest(Path(spec['rear_model'])/'model.zip'),norm_sha256=digest(Path(spec['rear_model'])/'vecnormalize.pkl'))
    if grid['rear_identity']!=expected:raise ValueError('Bay policy model identity differs')
    return spec,bank


def entry(path):
    spec,bank=checked_spec(path)
    return dict(target_id=bank['target_id'],accepted=True,spec=str(path),
                sha256={str(p):digest(p) for p in [path,spec['scene_config'],spec['bank'],spec['handoff_grid']]},
                scope='54 finite 2D rear-only cases; actual MORAI per-bay success is separate')


def read_catalog(path):
    catalog=json.loads(Path(path).read_text());result={}
    for item in catalog['targets']:
        if not item.get('accepted'):continue
        if item['target_id'] in result:raise ValueError('Duplicate target ID')
        for p,h in item['sha256'].items():
            if digest(p)!=h:raise ValueError('Changed target catalog evidence: '+p)
        spec,bank=checked_spec(item['spec'])
        if bank['target_id']!=item['target_id']:raise ValueError('Catalog bay identity mismatch')
        result[item['target_id']]=spec
    return result


def build(base_spec,output,targets=None):
    root=Path(output)
    if root.exists():raise ValueError('Use a new catalog directory')
    root.mkdir(parents=True);base=yaml.safe_load(Path(base_spec).read_text());config=load_config(base['scene_config'])
    seed=json.loads(Path(base['bank']).read_text());ids=[b['id'] for b in config['layout']['bays']]
    targets=ids if targets is None else targets
    if len(set(targets))!=len(targets) or set(targets)-set(ids):raise ValueError('Unknown/duplicate bay')
    result=dict(format=1,base_spec=str(base_spec),command_transmission=False,targets=[])
    for target in targets:
        try:
            if target==seed['target_id']:item=entry(base_spec)
            else:
                work=root/target;work.mkdir();bank=copy.deepcopy(seed);bank.update(target_id=target,certificate=dict(accepted=False,scope='Candidate seed only'))
                write_json(work/'seed_bank.json',bank);spec=copy.deepcopy(base);spec['bank']=str(work/'seed_bank.json')
                (work/'seed_spec.yaml').write_text(yaml.safe_dump(spec,sort_keys=False))
                measured=measure_grid(work/'seed_spec.yaml',work/'grid',tolerance=seed['position_tolerance_m'],
                                      yaw_degrees=seed['yaw_tolerance_rad']*180/3.141592653589793,speed_cap=base['speed_cap_mps'])
                item=entry(work/'grid/connection_spec.yaml') if measured['accepted'] else dict(target_id=target,accepted=False,result=measured)
        except (ValueError,RuntimeError,KeyError,StopIteration) as exc:item=dict(target_id=target,accepted=False,error=str(exc))
        result['targets'].append(item);write_json(root/'catalog.pending.json',result);(root/'catalog.pending.json').replace(root/'catalog.json')
        print(json.dumps(dict(target_id=target,accepted=item['accepted'],error=item.get('error'),result=item.get('result'))),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build');b.add_argument('--base-spec',default=DEFAULT_SPEC);b.add_argument('--output',required=True);b.add_argument('--targets',nargs='+')
    l=sub.add_parser('list');l.add_argument('--catalog',default=DEFAULT_CATALOG)
    a=p.parse_args()
    if a.command=='build':build(a.base_spec,a.output,a.targets)
    else:
        for key in read_catalog(a.catalog):print(key)


if __name__=='__main__':main()
