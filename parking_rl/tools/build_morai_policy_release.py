"""Select frozen learned policies by target on a common validation set.

Selection never generates a driving path. Checkpoints and normalization are
copied unchanged; the selected PPO alone decides every steering/speed action.
"""
import argparse,copy,json,shutil
from pathlib import Path
import yaml
from parking_rl.learning import write_json
from parking_rl.policy_deployment import digest


def retained(new,old):
    return (new['attempts']==old['attempts'] and new['clean_success_rate']>=old['clean_success_rate']
            and new['collision_rate']<=old['collision_rate'] and new['line_violation_rate']<=old['line_violation_rate'])


def score(metrics,steps):
    return (metrics['clean_success_rate'],-metrics['collision_rate'],-metrics['line_violation_rate'],
            -metrics['out_of_bounds_rate'],-metrics['timeout_rate'],-metrics['mean_center_error_m'],steps)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluations',default='rear_parking/reports/morai_policy_update_v8')
    p.add_argument('--output',default='rear_parking/deployments/morai_ppo_v8_20261110')
    a=p.parse_args();reports=Path(a.evaluations);root=Path(a.output)
    if root.exists():raise SystemExit('Preserve existing releases: choose a new output')
    candidates=json.loads((reports/'candidates.json').read_text())
    evaluations={key:json.loads((reports/key/'evaluation.json').read_text()) for key in candidates}
    baseline=evaluations['previous_61']['targets'];routes={};policies={}
    for target,old in baseline.items():
        eligible=[label for label,e in evaluations.items() if retained(e['targets'][target],old)]
        def rank(label):
            meta=json.loads((Path(candidates[label]['bundle'])/'metadata.json').read_text())
            return score(evaluations[label]['targets'][target],meta['timesteps'])
        label=max(eligible,key=rank)
        routes[target]=dict(policy=label,selection='per-target finite validation retention, then success/timeout/center error',
            validation=evaluations[label]['targets'][target],previous_validation=old)
    root.mkdir(parents=True)
    for label in sorted({r['policy'] for r in routes.values()}):
        source=candidates[label];directory=root/'policies'/label;directory.mkdir(parents=True)
        shutil.copytree(source['bundle'],directory/'policy')
        c=yaml.load(Path(source['config']).read_text(),Loader=yaml.CSafeLoader)
        c['direct_ppo']['runtime_policy_label']=label
        config=directory/'runtime.yaml';config.write_text(yaml.dump(c,Dumper=yaml.CSafeDumper,sort_keys=False))
        bundle=directory/'policy';meta=json.loads((bundle/'metadata.json').read_text())
        assert digest(bundle/'model.zip')==meta['model_sha256']
        policies[label]=dict(bundle=str(bundle.relative_to(root)),config=str(config.relative_to(root)),
            config_sha256=digest(config),source=source['source'],timesteps=meta['timesteps'],
            inputs=len(meta['preprocessing']['names']),
            sha256={name:digest(bundle/name) for name in ['model.zip','config.yaml','metadata.json','vecnormalize.pkl']})
    base=yaml.load(Path(candidates['previous_61']['config']).read_text(),Loader=yaml.CSafeLoader)
    base['direct_ppo']['scope']='Frozen per-target learned PPO release; finite validation selection, MORAI success unverified'
    catalog=root/'catalog.yaml';catalog.write_text(yaml.dump(base,Dumper=yaml.CSafeDumper,sort_keys=False))
    write_json(root/'deployment.json',dict(format=1,catalog_sha256=digest(catalog),policies=policies,targets=routes,
        evaluation_source=str(reports.resolve()),commands_sent=False,route_generation=False,
        scope='Validation was used for model selection; does not certify generalization or MORAI parking success'))
    print(json.dumps(dict(output=str(root),counts={label:sum(r['policy']==label for r in routes.values()) for label in policies}),indent=2))

if __name__=='__main__':main()
