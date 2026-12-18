"""Independent held-out evaluation, after routing is frozen. Never tunes routes."""
import argparse,json
from pathlib import Path
from parking_rl.env import load_config
from parking_rl.learning import fixed_cases,write_json,evaluation_result
from parking_rl.parallel_evaluation import evaluate_bundle


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release',default='rear_parking/deployments/morai_ppo_v8_20261110')
    p.add_argument('--output',default='rear_parking/reports/morai_policy_update_v8/held_out')
    a=p.parse_args();root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    release=Path(a.release);manifest=json.loads((release/'deployment.json').read_text())
    cases=fixed_cases('rear_parking/configs/ppo_map_catalog_v4/held_out.json')
    reports=Path('rear_parking/reports/morai_policy_update_v8')
    previous=reports/'previous_61'
    baseline=evaluate_bundle(previous/'policy',load_config(previous/'runtime.yaml'),cases,workers=3,progress_file=root/'baseline_progress.json')
    write_json(root/'baseline_all_84.json',baseline)
    rows=[]
    for label,policy in manifest['policies'].items():
        config=load_config(release/policy['config'])
        selected=[case for case in cases if manifest['targets'][config['layout']['bays'][case['options']['bay_index']]['id']]['policy']==label]
        if not selected:continue
        result=evaluate_bundle(release/policy['bundle'],config,selected,workers=3,progress_file=root/(label+'_progress.json'))
        write_json(root/('route_'+label+'.json'),result);rows.extend(result['episodes'])
    result=evaluation_result(rows,load_config(release/'catalog.yaml'))
    result.update(scope='Independent held-out episodes; not used to change the frozen routing',commands_sent=False)
    write_json(root/'release.json',result)
    print(json.dumps(dict(previous=baseline['aggregate'],release=result['aggregate']),indent=2),flush=True)

if __name__=='__main__':main()
