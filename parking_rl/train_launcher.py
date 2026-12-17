"""Resume near-bay PPO in a fresh run and open its Gymnasium log viewer."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo
import psutil
from .env import load_config
from .learning import fingerprint


ROOT=Path(__file__).resolve().parents[3]
STATE=ROOT/'rear_parking/runs/parking_near_bay_training'
CONFIG=ROOT/'rear_parking/configs/ppo_near_bay_v5/config.yaml'


def write_json(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def running(job,module,run):
    try:
        process=psutil.Process(job['pid'])
        return (process.is_running() and process.status()!=psutil.STATUS_ZOMBIE
            and abs(process.create_time()-job['created_at'])<.01
            and module in process.cmdline() and str(run) in process.cmdline())
    except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):return False


def checkpoint(config):
    expected=fingerprint(config);candidates=[]
    for run in (ROOT/'rear_parking/runs').glob('parking_near_bay*'):
        for bundle in [run/'initial',run/'final',*run.glob('checkpoint_*')]:
            try:
                metadata=json.loads((bundle/'metadata.json').read_text())
                if metadata['preprocessing']!=expected:continue
                if not (bundle/'model.zip').exists():continue
                if metadata['normalization'] and not (bundle/'vecnormalize.pkl').exists():continue
                candidates.append((int(metadata['timesteps']),bundle))
            except (OSError,ValueError,KeyError):continue
    if not candidates:raise RuntimeError('No compatible saved near-bay PPO checkpoint found')
    return max(candidates,key=lambda item:item[0])[1]


def open_view(run,env):
    if not env.get('DISPLAY'):
        print(f'No graphical display. Open later: {sys.executable} -m parking_rl.live_view --run {STATE}')
        return
    job_path=STATE/'viewer_job.json'
    if job_path.exists():
        job=json.loads(job_path.read_text())
        if running(job,'parking_rl.live_view',STATE):return
    command=[sys.executable,'-m','parking_rl.live_view','--run',str(STATE),
        '--ready-file',str(STATE/'viewer_ready.json')]
    ready=STATE/'viewer_ready.json'
    ready.unlink(missing_ok=True)
    log_path=STATE/'viewer.log'
    with log_path.open('w') as stream:
        process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    write_json(job_path,dict(pid=process.pid,created_at=psutil.Process(process.pid).create_time(),run=str(run)))
    deadline=time.monotonic()+20
    while not ready.exists() and process.poll() is None and time.monotonic()<deadline:time.sleep(.1)
    if process.poll() is not None:print(f'Viewer exited; learner is separate. See {log_path}')
    elif ready.exists():print('Gymnasium window opened.')
    else:print(f'Viewer is starting. See {log_path}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=32768)
    parser.add_argument('--no-view',action='store_true')
    args=parser.parse_args()
    if args.steps<=0:parser.error('--steps must be positive')
    STATE.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    with (STATE/'launcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        job_path=STATE/'learner_job.json'
        job=json.loads(job_path.read_text()) if job_path.exists() else None
        if job and running(job,'parking_rl.direct_ppo',Path(job['run'])):
            run=Path(job['run']);print(f'Already running (PID {job["pid"]}): {run}')
        else:
            # Do not duplicate a learner started manually with the same config.
            for process in psutil.process_iter(['pid','cmdline','create_time']):
                command=process.info['cmdline'] or []
                if 'parking_rl.direct_ppo' not in command or 'train' not in command or '--config' not in command:continue
                try:
                    path=Path(command[command.index('--config')+1])
                    if not path.is_absolute():path=Path(process.cwd())/path
                    if path.resolve()!=CONFIG:continue
                    run=Path(command[command.index('--output')+1])
                    if not run.is_absolute():run=Path(process.cwd())/run
                    job=dict(pid=process.pid,created_at=process.info['create_time'],run=str(run.resolve()),command=command)
                    print(f'Using existing learner (PID {process.pid}): {run}');break
                except (psutil.NoSuchProcess,psutil.AccessDenied,ValueError,IndexError):continue
            else:
                config=load_config(CONFIG);source=checkpoint(config)
                stop=Path(config['training']['stop_file'])
                if not stop.is_absolute():stop=ROOT/stop
                # Invoking this launcher is an explicit request to start/resume.
                stop.unlink(missing_ok=True)
                stamp=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S')
                run=Path(tempfile.mkdtemp(prefix=f'parking_near_bay_{stamp}_',dir=STATE.parent))
                log_path=run.with_suffix('.train.log')
                command=[sys.executable,'-m','parking_rl.direct_ppo','train','--config',str(CONFIG),
                    '--validation',str(CONFIG.parent/'validation.json'),'--resume',str(source),
                    '--steps',str(args.steps),'--output',str(run)]
                with log_path.open('w') as stream:
                    process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                job=dict(pid=process.pid,created_at=psutil.Process(process.pid).create_time(),run=str(run),
                    source=str(source),command=command,log=str(log_path))
                write_json(job_path,job)
                deadline=time.monotonic()+30
                while not (run/'initial/metadata.json').exists():
                    if process.poll() is not None:raise RuntimeError(f'Learner exited. See {log_path}\n{log_path.read_text()[-3000:]}')
                    if time.monotonic()>deadline:raise RuntimeError(f'Learner still initializing (PID {process.pid}). See {log_path}')
                    time.sleep(.1)
                print(f'Resumed from: {source}\nTraining PID: {process.pid}\nRun: {run}\nLog: {log_path}')
            write_json(job_path,job)
        write_json(STATE/'latest_run.json',dict(run=str(run)))
        if not args.no_view:open_view(run,env)


if __name__=='__main__':main()
