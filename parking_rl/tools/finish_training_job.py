#!/usr/bin/env python3
"""Track an existing bounded training job, then evaluate its final checkpoint."""
import argparse
import csv
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import time
import psutil


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);parser.add_argument('--cases',required=True)
    args=parser.parse_args();job=json.loads(Path(args.job).read_text());output=Path(job['output'])
    status_file=output.parent/(output.name+'.status.json')
    def status(phase,**values):
        data=dict(phase=phase,updated_at=datetime.now(timezone.utc).isoformat(),pid=job['pid'],**values)
        temporary=status_file.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(status_file)
    while not (output/'benchmark.json').exists():
        if not psutil.pid_exists(job['pid']):
            status('failed',reason='Training process exited without completed benchmark',log=job['log']);return
        progress=output/'progress.csv';latest={}
        if progress.exists():
            with progress.open() as stream:rows=list(csv.DictReader(stream))
            if rows:latest=rows[-1]
        validation=output/'validation.json';evaluation=None
        if validation.exists():
            try:
                evaluations=json.loads(validation.read_text())
                if evaluations:evaluation={k:evaluations[-1][k] for k in ('timesteps','stage','aggregate')}
            except json.JSONDecodeError:pass
        status('training',latest_progress=latest,latest_validation=evaluation)
        time.sleep(5)
    status('evaluating',benchmark=json.loads((output/'benchmark.json').read_text()))
    from parking_rl.env import load_config
    from parking_rl.learning import load_policy,evaluate,fixed_cases,write_json
    config=load_config(output/'final/config.yaml')
    selection_stage=config['training'].get('selection_stage')
    def score(result):
        metrics=result.get('stages',{}).get(str(selection_stage),result['aggregate']) if selection_stage is not None else result['aggregate']
        return metrics['success_rate'],-metrics['mean_position_error'],result['aggregate']['success_rate']
    command=job['command'];validation_path=command[command.index('--validation')+1]
    history=json.loads((output/'validation.json').read_text())
    candidates=[output/'final']
    if history:
        best=max(history,key=score)
        candidates.append(output/f"checkpoint_{best['timesteps']}")
    selection=[];limit=json.loads((output/'benchmark.json').read_text())['final_stage']
    for candidate in candidates:
        candidate_model,candidate_norm=load_policy(candidate,config)
        try:
            validation=evaluate(candidate_model,config,fixed_cases(validation_path),candidate_norm,stage_limit=limit,
                                deterministic=config['training'].get('eval_deterministic',True))
            selection.append(dict(bundle=str(candidate),validation=validation))
        finally:
            if candidate_norm is not None:candidate_norm.close()
    chosen=max(selection,key=lambda row:score(row['validation']))
    shutil.copytree(chosen['bundle'],output/'selected')
    write_json(output/'model_selection.json',dict(source=chosen['bundle'],criterion='validation only; no held-out tuning',
                                                selection_stage=selection_stage,candidates=selection))
    model,norm=load_policy(output/'selected',config)
    try:
        results={}
        for source in ('truth','noisy'):
            results[source]=evaluate(model,config,fixed_cases(args.cases),norm,source=source,
                                     deterministic=config['training'].get('eval_deterministic',True),
                                     record=output/'held_out_trajectories'/source)
            write_json(output/'held_out_evaluation.json',results)
        status('completed',environment_steps=json.loads((output/'benchmark.json').read_text())['environment_steps'],
               evaluation={s:r['aggregate'] for s,r in results.items()},
               report=str(output/'held_out_evaluation.json'),model=str(output/'selected/model.zip'),
               selected_validation=chosen['validation']['aggregate'])
    finally:
        if norm is not None:norm.close()


if __name__=='__main__':main()
