"""Generate a new compact-slot curriculum without mutating historical artifacts."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .geometry import rotation
from .model import footprint
from .parallel_parking import resize_config
from .parallel_curriculum import matching_band


def compact_finish_state(rng,bay,vehicle):
    # Synthetic initial conditions, not demonstrations or measured MORAI poses.
    rear_offset=(vehicle['front']-vehicle['rear'])/2
    xy=np.array([bay['x'],bay['y']])+rotation(bay['yaw'])@[
        -rear_offset+rng.uniform(.32,.42),rng.uniform(-.035,.035)]
    return dict(x=float(xy[0]),y=float(xy[1]),yaw=float(bay['yaw']+rng.uniform(-.012,.012)),
                speed=0.,steer=0.,gear=int(rng.choice([-1,1])))


def build(source,output,depth=5.5,width=2.2):
    root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve existing configs: choose a new output directory')
    c=resize_config(source,depth,width);env=ParkingEnv(c);audit=[]
    try:
        for index,bay in enumerate(c['layout']['bays']):
            if bay.get('parking_style')!='parallel':continue
            previous=source['layout']['bays'][index];bank={'finish':[]}
            for n in range(20):
                seed=28000000+index*100+n;rng=np.random.default_rng(seed)
                state=compact_finish_state(rng,bay,c['vehicle'])
                env.reset(options=dict(stage=3,bay_index=index,state=state))
                if env.success_geometry() or env.paint.contact_ids(footprint(env.state,env.c)):
                    raise ValueError('Invalid compact finish start')
                bank['finish'].append(dict(state=state,source='SYNTHETIC_COMPACT_INITIAL_CONDITION',source_seed=seed))
            for band in ('entry_late','entry_early'):
                rows=previous['curriculum_starts'][band];kept=[]
                for row in rows:
                    try:env.reset(options=dict(stage=3,bay_index=index,state=row['state']))
                    except ValueError:continue
                    if matching_band(env)==band and not env.success_geometry() and not env.paint.contact_ids(footprint(env.state,env.c)):
                        kept.append(copy.deepcopy(row)|dict(revalidated_slot_m=[depth,width]))
                if not kept:raise ValueError(f'No valid {band} starts after resizing')
                bank[band]=kept
            bay['curriculum_starts']=bank
            audit.append(dict(target=bay['id'],starts={k:len(v) for k,v in bank.items()}))
        # Independent fixed poses, not samples from the training bank.
        old_full=json.loads(Path(source['auto_training']['comparison_manifests'][0]).read_text())
        full=copy.deepcopy(old_full);full.update(scope='Compact synthetic parallel slots; full aisle starts',slot_m=[depth,width])
        for case in full['cases']:env.reset(seed=case['seed'],options=case['options']|dict(stage=3))
        manifests={}
        for band in ('finish','entry_late','entry_early','full'):
            if band=='full':manifests[band]=full;continue
            original=json.loads(Path(source['auto_training']['profiles'][['finish','entry_late','entry_early'].index(band)]['validation']).read_text())
            cases=[]
            for ordinal,case in enumerate(original['cases']):
                item=copy.deepcopy(case);index=item['options']['bay_index'];bay=c['layout']['bays'][index]
                if bay.get('parking_style')=='parallel' and band=='finish':
                    seed=28100000+ordinal;item['seed']=seed
                    item['options']['state']=compact_finish_state(np.random.default_rng(seed),bay,c['vehicle'])
                env.reset(seed=item['seed'],options=item['options']|dict(stage=3))
                if bay.get('parking_style')=='parallel' and (env.success_geometry() or env.paint.contact_ids(footprint(env.state,env.c))):
                    raise ValueError('Resized validation start requires regeneration')
                cases.append(item)
            manifests[band]=dict(split='validation',scope='Independent initial conditions, revalidated in compact geometry',slot_m=[depth,width],cases=cases)
        root.mkdir(parents=True)
        for band,manifest in manifests.items():
            (root/f'validation_{band}.json').write_text(json.dumps(manifest,indent=2)+'\n')
        for profile,band in zip(c['auto_training']['profiles'],['finish','entry_late','entry_early','full']):
            profile['name']='compact_parallel_'+band;profile['validation']=str(root/f'validation_{band}.json')
        c['auto_training']['comparison_manifests']=[str(root/'validation_full.json')]
        c['layout']['compact_start_note']='Synthetic finish starts; other TRAIN snapshots revalidated, not claimed successful full trajectories in resized geometry'
        (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
        manual=copy.deepcopy(c);manual['simulation']['parallel_curriculum_band']=None
        (root/'full_start.yaml').write_text(yaml.safe_dump(manual,sort_keys=False))
        (root/'geometry_audit.json').write_text(json.dumps(dict(slot_m=[depth,width],regions=audit,
            starts_not_demonstrations=True,full_maneuver_success_not_established=True),indent=2)+'\n')
        return audit
    finally:env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--depth',type=float,default=5.5);parser.add_argument('--width',type=float,default=2.2)
    a=parser.parse_args();print(build(load_config(a.source),a.output,a.depth,a.width))


if __name__=='__main__':main()
