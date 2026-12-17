"""Generate reproducible, map-valid distant validation starts (never training data)."""
import argparse
import copy
from pathlib import Path
from .aisle_starts import start_distances,valid_start_distance,apply_start_profile
from .env import ParkingEnv,load_config
from .learning import write_json


def generate(config):
    reports=[]
    for index,profile in enumerate(config['auto_training']['profiles']):
        output=Path(profile['validation'])
        if output.exists():raise ValueError(f'Preserve existing manifest: {output}')
        c=apply_start_profile(copy.deepcopy(config),profile);e=ParkingEnv(c);cases=[];distances=[]
        try:
            eligible=c['simulation']['aisle_start'].get('target_ids')
            for bay_index,bay in enumerate(c['layout']['bays']):
                if eligible is not None and bay['id'] not in eligible:continue
                gears=config['auto_training'].get('validation_gears',(-1,1))
                if not gears or any(g not in (-1,1) for g in gears):raise ValueError('Invalid validation gears')
                for gear in gears:
                    repeats=config['auto_training'].get('validation_repeats_by_style',{}).get(bay.get('parking_style','rviz_rear'),1)
                    for repeat in range(repeats):
                        seed=config['auto_training'].get('validation_seed_base',10400000)+index*100000+bay_index*100+2*repeat+(gear==1)
                        _,info=e.reset(seed=seed,options=dict(stage=3,start_mode='aisle',bay_index=bay_index))
                        state=info['initial_state']|dict(gear=gear)
                        e.reset(seed=seed,options=dict(stage=3,bay_index=bay_index,state=state,start_kind='aisle'))
                        assert valid_start_distance(e.state,e.bay,c)
                        distance,gap=start_distances(e.state,e.bay,e.c);distances.append((distance,gap))
                        suffix=f'_r{repeat}' if repeats>1 else ''
                        cases.append(dict(name=f'far_p{index}_{bay["id"]}_g{gear}{suffix}',stage=3,seed=seed,
                                          options=dict(bay_index=bay_index,state=state,start_kind='aisle')))
            summary=dict(profile=profile['name'],cases=len(cases),
                         min_goal_distance_m=min(x[0] for x in distances),max_goal_distance_m=max(x[0] for x in distances),
                         min_entrance_body_gap_m=min(x[1] for x in distances))
            write_json(output,dict(split='validation',scope='Distant starts, map geometry only; not MORAI free-space verification',
                                   constraints=c['simulation']['aisle_start'],summary=summary,cases=cases))
            reports.append(summary)
        finally:e.close()
    return reports


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True)
    args=p.parse_args();print(generate(load_config(args.config)))


if __name__=='__main__':main()
