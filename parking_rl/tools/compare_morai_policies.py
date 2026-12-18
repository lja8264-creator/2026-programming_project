"""Freeze and compare completed PPO bundles on the same recorded validation starts."""
import copy,json,shutil
from pathlib import Path
import yaml
from parking_rl.env import load_config
from parking_rl.learning import fixed_cases,write_json
from parking_rl.parallel_evaluation import evaluate_bundle

ROOT=Path('rear_parking/reports/morai_policy_update_v8')

def main():
    base=load_config('rear_parking/configs/ppo_map_catalog_v4/config.yaml')
    controller=Path(json.loads(Path('rear_parking/runs/parking_curriculum_training/latest_controller.json').read_text())['controller'])
    best=Path(json.loads((controller/'best_by_profile.json').read_text())['0']['bundle'])
    latest=controller/'round_008/checkpoint_5405618'
    candidates={'previous_61':Path('rear_parking/configs/ppo_map_catalog_v4/warm_start'),'retained_68':best,'latest_68':latest}
    cases=fixed_cases('rear_parking/configs/ppo_map_catalog_v4/validation.json')
    manifest={}
    for label,source in candidates.items():
        root=ROOT/label;root.mkdir(parents=True,exist_ok=False);bundle=root/'policy';bundle.mkdir()
        for name in ['model.zip','config.yaml','metadata.json','vecnormalize.pkl']:shutil.copy2(source/name,bundle/name)
        c=load_config(bundle/'config.yaml')
        assert c['vehicle']==base['vehicle']
        assert c['layout']['world_origin']==base['layout']['world_origin'] and c['layout']['world_yaw']==base['layout']['world_yaw']
        for old,new in zip(base['layout']['bays'],c['layout']['bays']):
            assert old['id']==new['id'] and old['polygon']==new['polygon']
        c['direct_ppo']['live_map_region_veto']=base['direct_ppo'].get('live_map_region_veto',True)
        c['direct_ppo']['target_ids']=copy.deepcopy(base['direct_ppo']['target_ids'])
        config=root/'runtime.yaml';config.write_text(yaml.dump(c,Dumper=yaml.CSafeDumper,sort_keys=False))
        manifest[label]=dict(source=str(source.resolve()),bundle=str(bundle.resolve()),config=str(config.resolve()))
        write_json(ROOT/'candidates.json',manifest)
        print('Evaluating',label,flush=True)
        result=evaluate_bundle(bundle,c,cases,workers=3,progress_file=root/'progress.json')
        write_json(root/'evaluation.json',result)
        print(label,result['aggregate'],flush=True)

if __name__=='__main__':main()
