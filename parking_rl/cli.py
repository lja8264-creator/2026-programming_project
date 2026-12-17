import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
from gymnasium.utils.env_checker import check_env
from .env import ParkingEnv, load_config


def main():
    parser=argparse.ArgumentParser(description='Independent rear-parking RL tools; no vehicle commands')
    parser.add_argument('--config',default='rear_parking/configs/default.yaml')
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('check')
    m=sub.add_parser('manual');m.add_argument('--stage',type=int,default=1);m.add_argument('--record',default='rear_parking/reports/manual.json');m.add_argument('--bay',help='Target bay ID, e.g. angled_09')
    m.add_argument('--start-mode',choices=['curriculum','aisle','mixed_aisle'])
    p=sub.add_parser('replay');p.add_argument('record');p.add_argument('--headless',action='store_true')
    tr=sub.add_parser('train');tr.add_argument('--steps',type=int,default=100000);tr.add_argument('--output',required=True);tr.add_argument('--resume');tr.add_argument('--validation',default='rear_parking/configs/validation.json')
    ev=sub.add_parser('evaluate');ev.add_argument('--model',required=True);ev.add_argument('--cases',default='rear_parking/configs/held_out.json');ev.add_argument('--source',choices=['truth','noisy','both'],default='both');ev.add_argument('--output',required=True);ev.add_argument('--record');ev.add_argument('--render',action='store_true');ev.add_argument('--stage-limit',type=int,default=5)
    ev.add_argument('--stochastic',action='store_true',help='Sample the trained PPO policy with a fixed per-case seed; do not update weights/statistics')
    ex=sub.add_parser('exploration');ex.add_argument('--output',default='rear_parking/reports/exploration.json')
    b=sub.add_parser('benchmark');b.add_argument('--steps',type=int,default=2000);b.add_argument('--output',default='rear_parking/reports/env_benchmark.json')
    mo=sub.add_parser('morai-preview');mo.add_argument('--model',required=True);mo.add_argument('--contract',default='rear_parking/configs/morai.yaml')
    ca=sub.add_parser('calibrate');ca.add_argument('record');ca.add_argument('--output',required=True);ca.add_argument('--fit',action='store_true')
    ac=sub.add_parser('acceptance');ac.add_argument('report');ac.add_argument('--output',default='rear_parking/reports/acceptance.json');ac.add_argument('--criteria',default='rear_parking/configs/acceptance.yaml')
    au=sub.add_parser('auto-train');au.add_argument('--output',required=True);au.add_argument('--resume')
    ast=sub.add_parser('auto-status');ast.add_argument('--output',required=True);ast.add_argument('--full',action='store_true')
    asp=sub.add_parser('auto-stop');asp.add_argument('--output',required=True)
    up=sub.add_parser('upgrade-paint');up.add_argument('--model',required=True);up.add_argument('--output',required=True)
    ud=sub.add_parser('upgrade-drivable');ud.add_argument('--model',required=True);ud.add_argument('--output',required=True)
    args=parser.parse_args();config=load_config(args.config)
    if args.command=='check':
        env=ParkingEnv(config);check_env(env,skip_render_check=False);env.close();print('Gymnasium check_env: PASS')
    elif args.command=='manual':manual(config,args.stage,args.record,args.bay,args.start_mode)
    elif args.command=='replay':print(json.dumps(replay(args.record,args.headless),indent=2))
    elif args.command=='morai-preview':
        from .morai import preview
        preview(config,args.model,args.contract)
    elif args.command=='calibrate':
        from .calibration import compare
        print(json.dumps(compare(config,args.record,args.output,args.fit),indent=2))
    elif args.command=='acceptance':
        from .acceptance import assess
        print(json.dumps(assess(args.report,args.criteria,args.output),indent=2))
    elif args.command=='upgrade-paint':
        from .migration import upgrade_paint
        print(json.dumps(upgrade_paint(args.model,config,args.output),indent=2))
    elif args.command=='upgrade-drivable':
        from .migration import upgrade_drivable
        print(json.dumps(upgrade_drivable(args.model,config,args.output),indent=2))
    elif args.command=='auto-train':
        from .auto_train import run_auto
        run_auto(args.config,args.output,args.resume)
    elif args.command=='auto-status':
        import csv
        import psutil
        status=json.loads((Path(args.output)/'auto_status.json').read_text())
        try:
            process=psutil.Process(status['pid'])
            command=process.cmdline()
            recognized=('auto-train' in command or any(m in command for m in ['parking_rl.parallel_tracking','parking_rl.front_tracking']) and 'train' in command)
            status['controller_alive']=(process.is_running() and process.status()!=psutil.STATUS_ZOMBIE
                                        and recognized)
        except psutil.NoSuchProcess:status['controller_alive']=False
        except psutil.AccessDenied:status['controller_alive']=None
        active=status.get('active_run')
        if active and (Path(active)/'progress.csv').exists():
            with (Path(active)/'progress.csv').open() as stream:rows=list(csv.DictReader(stream))
            status['latest_progress']=rows[-1] if rows else {}
        if not args.full:
            history=status.pop('history',[])
            if history:
                last=history[-1];status['last_validation']={
                    'round':last['round'],'profile':last['profile_name'],
                    'horizon_seconds':last['validation'].get('horizon_seconds'),
                    'stages':last['validation']['stages'],'styles':last['validation'].get('styles',{}),
                    'regions':last['validation'].get('regions',{}),
                    'stale_rounds':last['stale_rounds']}
                compared=Path(last['bundle']).parent/'comparison_validation.json'
                if compared.exists():
                    comparison=json.loads(compared.read_text())
                    status['last_validation']['full_start_comparison']=comparison.get('styles',{})
                    status['last_validation']['full_start_comparison_horizon_seconds']=comparison.get('horizon_seconds')
            status.pop('held_out',None)
        print(json.dumps(status,indent=2,ensure_ascii=False))
    elif args.command=='auto-stop':
        root=Path(args.output)
        if not (root/'auto_status.json').exists():raise ValueError('No automatic training state at this output')
        (root/'STOP').touch();print('Stop requested; the controller will preserve its checkpoint at the next stop check.')
    else:
        from .learning import train,evaluate,load_policy,fixed_cases,exploration,write_json
        if args.command=='train':
            print(json.dumps(train(config,args.output,args.steps,args.validation,args.resume),indent=2))
        elif args.command=='evaluate':
            model,norm=load_policy(args.model,config)
            result={}
            sources=['truth','noisy'] if args.source=='both' else [args.source]
            for source in sources:
                result[source]=evaluate(model,config,fixed_cases(args.cases),norm,args.stage_limit,source,
                                        Path(args.record)/source if args.record else None,args.render,deterministic=not args.stochastic)
            write_json(args.output,result)
            print(json.dumps({s:r['aggregate']|dict(by_parking_style=r.get('styles',{}),by_region=r.get('regions',{}))
                              for s,r in result.items()},indent=2))
            if norm is not None:norm.close()
        elif args.command=='exploration':
            result=exploration(config);write_json(args.output,result)
            print(json.dumps({k:v for k,v in result.items() if k not in ('actions','physical_responses')},indent=2))
        elif args.command=='benchmark':
            import psutil
            env=ParkingEnv(config);env.action_space.seed(99);env.reset(seed=99)
            begin=time.perf_counter()
            for _ in range(args.steps):
                _,_,t,tr,_=env.step(env.action_space.sample())
                if t or tr:env.reset()
            elapsed=time.perf_counter()-begin
            result=dict(steps=args.steps,wall_seconds=elapsed,steps_per_second=args.steps/elapsed,
                        rss_mb=psutil.Process().memory_info().rss/1024**2)
            env.close();write_json(args.output,result);print(json.dumps(result,indent=2))


def manual(config,stage,path,bay_id=None,start_mode=None):
    from .manual import manual as run_manual
    run_manual(config,stage,path,bay_id,start_mode)


def replay(path,headless=False):
    data=json.loads(Path(path).read_text());env=ParkingEnv(data['config'],render_mode=None if headless else 'human')
    env.reset(seed=data['seed'],options=data['options'])
    if env.initial_state!=data['initial']:raise ValueError('Recorded reset no longer reproduces initial state')
    max_error=0.;info={}
    for index,row in enumerate(data['steps']):
        _,_,t,tr,info=env.step(row['action'])
        actual=np.array(list(info['state'].values()));expected=np.array(list(row['state'].values()))
        max_error=max(max_error,float(np.max(np.abs(actual-expected))))
        if t or tr:
            if index!=len(data['steps'])-1:raise ValueError('Replay terminated before recording')
            break
    env.close()
    if max_error>1e-6:raise ValueError(f'Replay mismatch: {max_error}')
    return dict(steps=len(data['steps']),max_state_error=max_error,reason=info.get('reason'))


if __name__=='__main__':main()
