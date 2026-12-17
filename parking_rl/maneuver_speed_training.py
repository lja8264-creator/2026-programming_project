"""Explicit transition to a separate 3km/h PPO project; no vehicle commands."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
from .env import load_config
from .learning import fingerprint
from .parking_curriculum import STATE,ROOT,alive,launch
from .speed_profile import build_maneuver


def current_source(state=STATE):
    state=Path(state);project=json.loads((state/'training_project.json').read_text())
    template=Path(project['config']);source=Path(project['initial_bundle'])
    job_path=state/'job.json'
    if job_path.exists():
        job=json.loads(job_path.read_text());best_path=Path(job['controller'])/'best_by_profile.json'
        if best_path.exists():
            best=json.loads(best_path.read_text());status=Path(job['controller'])/'auto_status.json'
            profile=str(json.loads(status.read_text()).get('profile',0))if status.exists()else '0'
            if profile in best:source=Path(best[profile]['bundle'])
    if fingerprint(load_config(source/'config.yaml'))!=fingerprint(load_config(template)):
        raise ValueError('Current best policy and training project contracts differ')
    return template,source


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--no-view',action='store_true')
    parser.add_argument('--envs',type=int,default=8)
    parser.add_argument('--eval-workers',type=int,default=8)
    parser.add_argument('--rounds',type=int)
    parser.add_argument('--steps',type=int)
    args=parser.parse_args()
    if args.envs not in (1,2,4,8,16) or args.eval_workers<1:
        parser.error('Use 1, 2, 4, 8, or 16 environments and positive evaluation workers')
    if any(v is not None and v<=0 for v in (args.steps,args.rounds)):
        parser.error('Training budgets must be positive')
    template,source=current_source();c=load_config(template)
    launch_args=SimpleNamespace(no_view=args.no_view,envs=args.envs,eval_workers=args.eval_workers,
        rounds=args.rounds,steps=args.steps,
        case_mode='curriculum'if c['auto_training'].get('custom_curriculum',False)else'mixed',config=None)
    if c['simulation'].get('maneuver_speed_profile') is not None:
        if not args.prepare_only:launch(launch_args)
        else:print(json.dumps({'config':str(template),'source':str(source),'already_prepared':True}))
        return
    if not args.prepare_only:
        job_file=STATE/'job.json'
        if job_file.exists():
            job=json.loads(job_file.read_text())
            if alive(job):
                (Path(job['controller'])/'STOP').touch()
                print('Saving the current training before changing its speed project.',flush=True)
                # A fixed 210-case validation may already be in progress.
                # Wait for its normal completion instead of failing mid-save.
                deadline=time.monotonic()+300
                while alive(job) and time.monotonic()<deadline:time.sleep(.2)
                if alive(job):raise RuntimeError('Save is still running; speed project was not changed. Retry after it finishes.')
        template,source=current_source()
    parent=Path(tempfile.mkdtemp(prefix='parking_speed_transition_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_',
        dir=ROOT/'rear_parking/runs'))
    project=parent/'project';report=build_maneuver(source,template,project)
    print(json.dumps({'config':report['config'],'source':str(source),'active_training_changed':False}),flush=True)
    if not args.prepare_only:
        launch_args.config=str(project/'config.yaml');launch(launch_args)


if __name__=='__main__':main()
