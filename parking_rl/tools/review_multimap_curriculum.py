"""Frozen checkpoint assessment before increasing curriculum exposure."""
import argparse
import json
from pathlib import Path
from parking_rl.env import load_config
from parking_rl.fresh_multimap_training import assessment, balanced_cases
from parking_rl.learning import fixed_cases, write_json
from parking_rl.parking_curriculum import latest_saved_bundle


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    project=Path(args.project).resolve();output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    state=json.loads((project/'continuous/auto_status.json').read_text())
    bundle=latest_saved_bundle(project/'continuous',Path(state['resume']))
    config=load_config(project/'config.yaml')
    manifests=json.loads((project/'validation_manifests.json').read_text())
    report=dict(bundle=str(bundle),stage=state['profile'],scopes={})
    write_json(output/'source_status.json',state)
    scopes=[('current',int(state['profile']),90)]
    if int(state['profile'])<3:scopes.append(('next',int(state['profile'])+1,90))
    scopes.append(('finish_retention',0,36))
    for label,stage,count in scopes:
        cases=balanced_cases(fixed_cases(manifests[str(stage)]),count)
        result=assessment(bundle,config,cases,output,workers=4)
        write_json(output/f'{label}.json',result)
        report['scopes'][label]=dict(stage=stage,aggregate=result['aggregate'],
            maps=result['maps'],task_groups=result['task_groups'])
        write_json(output/'summary.json',report)
        print(json.dumps(dict(scope=label,stage=stage,attempts=result['aggregate']['attempts'],
            clean_success_rate=result['aggregate']['clean_success_rate'],
            main_clean_success_rate=result['maps']['main']['clean_success_rate'])),flush=True)


if __name__=='__main__':main()
