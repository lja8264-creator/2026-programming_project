"""Read-only live evaluation of completed hierarchy checkpoints, never learner episodes."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .env import load_config
from .hierarchy import ApproachEnv,FrozenApproach


def read_json(path):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return None


def latest_model(root):
    root=Path(root);state=read_json(root/'status.json') or {}
    candidates=sorted(root.glob('round_*'),reverse=True)
    if state.get('resume'):candidates.append(Path(state['resume']))
    for path in candidates:
        if all((path/name).exists() for name in ['metadata.json','config.yaml','model.zip','vecnormalize.pkl']):return path
    raise RuntimeError('No completed approach checkpoint available')


def learner_label(root):
    import psutil
    s=read_json(Path(root)/'status.json') or {};phase=s.get('phase','unknown')
    try:
        p=psutil.Process(s['pid']);alive=p.is_running() and p.status()!=psutil.STATUS_ZOMBIE
    except (KeyError,psutil.NoSuchProcess):alive=False
    return dict(alive=alive,phase=phase,round=s.get('round'),label=f"LEARNER: {phase.upper()} | round {s.get('round','?')}" if alive else 'LEARNER: STOPPED')


def main():
    import pygame
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    p.add_argument('--ready-file');p.add_argument('--max-frames',type=int);args=p.parse_args()
    root=Path(args.run);episode=0;frames=0;running=True;paused=False;ready=False
    pygame.display.init()
    try:
        while running:
            model_path=latest_model(root);config=load_config(model_path/'config.yaml');meta=read_json(model_path/'metadata.json')
            bank=meta['bank_path'];rear=meta['rear_bundle'];policy=FrozenApproach(model_path,config,bank,rear);env=ApproachEnv(config,bank,rear)
            try:
                obs,info=env.reset(seed=63000000+episode);episode+=1;finished_at=None;next_step=0.
                while running:
                    for event in pygame.event.get():
                        if event.type==pygame.QUIT:running=False
                        elif event.type==pygame.KEYDOWN:
                            if event.key==pygame.K_ESCAPE:running=False
                            elif event.key==pygame.K_p:paused=not paused
                            elif event.key==pygame.K_n:finished_at=time.monotonic()-4.
                            elif event.key==pygame.K_m:env.base.full_map_view=not env.base.full_map_view
                    if not running:break
                    now=time.monotonic()
                    if not paused and finished_at is None and now>=next_step:
                        action,_=policy.predict(obs,deterministic=True)
                        obs,reward,t,u,info=env.step(action);next_step=now+config['simulation']['dt']
                        if t or u:finished_at=time.monotonic()
                    env.base.render_mode='human';env.base.render();env.base.render_mode=None
                    status=learner_label(root)
                    pygame.display.set_caption('Parking - LATEST MODEL EVALUATION (not a training episode)')
                    font=pygame.font.Font(None,25)
                    lines=[f"READ-ONLY MODEL EVALUATION | {model_path.name} | episode {episode}",status['label'],
                        f"Phase: {info.get('phase','approach')} | result: {info['reason']} | {'VIEW PAUSED' if paused else 'P: pause  N: next start  M: map  ESC: close'}"]
                    for i,line in enumerate(lines):env.base.screen.blit(font.render(line,True,(255,235,120)),(15,710+i*27))
                    pygame.display.flip();frames+=1
                    if not ready and args.ready_file:
                        Path(args.ready_file).write_text(json.dumps(dict(window_created=True,display_driver=pygame.display.get_driver(),
                            mode='read_only_latest_model_evaluation',model=str(model_path),learner=status,seed=63000000,initial=env.base.initial_state)))
                        ready=True
                    if args.max_frames is not None and frames>=args.max_frames:running=False;break
                    if finished_at is not None and not paused and time.monotonic()-finished_at>=3.:break
                    pygame.time.wait(20)
            finally:env.close();policy.close();pygame.display.init()
    finally:pygame.display.quit()


if __name__=='__main__':main()
