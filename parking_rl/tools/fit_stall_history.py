"""Audited local neural warm start, PPO updates, then independent evaluation."""
import json
import argparse
from pathlib import Path
import yaml
from parking_rl.env import load_config
from parking_rl.learning import train,write_json
from parking_rl.stall_demonstrations import fit
from parking_rl.stall_recovery import RecoveryEnv,assess,make_bank,key


def main(output_path='rear_parking/runs/morai_stall_history_fit_20261110_01',epochs=1500,recalibrate=False,steps=8192):
    experiment=Path('rear_parking/runs/morai_stall_history_20261110_01')
    output=Path(output_path)
    source=Path('rear_parking/runs/parking_recovery_fit_20261110_02/model')
    dataset=experiment/'dataset'
    fit(experiment,dataset,source,output,epochs=epochs,recalibrate=recalibrate)
    config=load_config(experiment/'config.yaml')
    description=json.loads((dataset/'dataset.json').read_text())
    config['training']['demonstration_anchor']=dict(dataset=str(dataset.resolve()),
        sha256=description['splits']['train']['sha256'],steps=4,batch_size=256,
        coefficient=.1,action_weights=[1.,4.])
    (output/'ppo_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    options=json.loads((experiment/'recorded.json').read_text())['options']
    final_starts=make_bank(config,options,26111004,24)
    known={key(r) for r in config['direct_ppo']['training_starts']}
    known|={key(row['options']) for row in description['episodes']}
    for name in ('validation.json','held_out.json'):
        known|={key(row['options']) for row in json.loads((experiment/name).read_text())['cases']}
    if known & {key(row) for row in final_starts}:raise ValueError('Final evaluation overlaps prior data')
    final=dict(split='held_out',cases=[dict(name=f'history_final_{i:03d}',seed=26112000+i,
        stage=3,options=row) for i,row in enumerate(final_starts)])
    write_json(output/'final_heldout_manifest.json',final)
    result=train(config,output/'ppo',steps,experiment/'validation.json',output/'model',RecoveryEnv)
    candidate=output/'ppo/final'
    validation=json.loads((experiment/'validation.json').read_text())
    assessed=assess(candidate,config,validation,output/'ppo_validation.json')
    assessed.update(timesteps=result['final_timesteps'],stage=3)
    write_json(output/'ppo/validation.json',[assessed])
    diagnosis=assess(candidate,config,dict(cases=[dict(name='recorded_training_stall',stage=3,
        seed=411119,options=options)]),output/'ppo_recorded_diagnosis.json')
    held=assess(candidate,config,final,output/'final_heldout.json')
    write_json(output/'result.json',dict(bundle=str(candidate),input_count=68,
        warm_start='offline successful demonstrations; supervised epochs are not PPO timesteps',
        ppo_environment_steps=result['environment_steps'],validation=assessed['aggregate'],
        recorded_training_stall=diagnosis['aggregate'],held_out=held['aggregate'],
        commands_sent=False,automatic_deployment=False,morai_parking_verified=False,
        scope='Local recovery candidate; broad bay-17 retention and MORAI trial still required'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='rear_parking/runs/morai_stall_history_fit_20261110_01')
    parser.add_argument('--epochs',type=int,default=1500)
    parser.add_argument('--steps',type=int,default=8192)
    parser.add_argument('--recalibrate',action='store_true')
    args=parser.parse_args()
    if min(args.epochs,args.steps)<1:parser.error('epochs/steps must be positive')
    main(args.output,args.epochs,args.recalibrate,args.steps)
