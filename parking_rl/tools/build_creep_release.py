"""Clone a frozen PPO release with an explicit, separately tested actuator profile."""
import argparse,json,shutil
from pathlib import Path
import yaml
from parking_rl.policy_deployment import digest
from parking_rl.direct_live import live_speed_deadband

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--parent',default='rear_parking/deployments/morai_ppo_v8_20261110')
p.add_argument('--output',required=True);p.add_argument('--deadband',type=float,default=.01)
a=p.parse_args();source=Path(a.parent);root=Path(a.output)
if root.exists():raise SystemExit('Preserve existing releases; choose a new output')
shutil.copytree(source,root)
d=json.loads((root/'deployment.json').read_text())
for label,policy in d['policies'].items():
    config=root/policy['config'];c=yaml.load(config.read_text(),Loader=yaml.CSafeLoader)
    c['direct_ppo']['live_speed_deadband_mps']=a.deadband
    c['direct_ppo']['runtime_policy_label']=label+'_creep_v1'
    live_speed_deadband(c)
    config.write_text(yaml.dump(c,Dumper=yaml.CSafeDumper,sort_keys=False));policy['config_sha256']=digest(config)
    for name,expected in policy['sha256'].items():assert digest(root/policy['bundle']/name)==expected
catalog=root/'catalog.yaml';c=yaml.load(catalog.read_text(),Loader=yaml.CSafeLoader)
c['direct_ppo']['scope']='Same frozen PPO weights with explicit experimental low-speed actuator profile'
catalog.write_text(yaml.dump(c,Dumper=yaml.CSafeDumper,sort_keys=False));d['catalog_sha256']=digest(catalog)
d['execution_profile']=dict(parent=str(source),live_speed_deadband_mps=a.deadband,policy_weights_changed=False,
    parent_validation_is_not_new_profile_validation=True,parking_success='UNVERIFIED')
(root/'deployment.json').write_text(json.dumps(d,indent=2)+'\n');print(root)
