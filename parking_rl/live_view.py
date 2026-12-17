"""Read-only visualization of actual training commands, with verified dynamics replay.

Does not load/train a policy, change checkpoints, or send ROS/MORAI commands.
The live view follows available log rows; R replays a captured completed episode.
"""
from collections import deque
import csv
import json
from pathlib import Path
import time
import numpy as np
from .env import ParkingEnv,load_config
from .model import State,footprint


def resolve_run(path):
    root=Path(path)
    if (root/'latest_run.json').exists():
        return Path(json.loads((root/'latest_run.json').read_text())['run'])
    return root


def learner_status(root,run):
    """Distinguish an updating learner, frozen validation, and completed logs."""
    import psutil
    path=Path(root)/'auto_status.json'
    if not path.exists():
        finished=(Path(run)/'benchmark.json').exists()
        job=Path(root)/'learner_job.json'
        if not finished and job.exists():
            state=json.loads(job.read_text())
            try:
                process=psutil.Process(state['pid'])
                alive=process.is_running() and process.status()!=psutil.STATUS_ZOMBIE
                matches=str(Path(run).resolve()) in ' '.join(process.cmdline())
            except (psutil.NoSuchProcess,psutil.AccessDenied):alive=False;matches=False
            if alive and matches:
                return dict(phase='running',training=None,label='LEARNER RUNNING - training / periodic validation')
            return dict(phase='process_exited',training=False,label='LEARNER STOPPED - saved logs only')
        return dict(phase='finished' if finished else 'unknown',training=False if finished else None,
                    label='LEARNING FINISHED' if finished else 'LOG VIEW - learner status unverified')
    state=json.loads(path.read_text());phase=state['phase']
    try:
        process=psutil.Process(state['pid'])
        alive=process.is_running() and process.status()!=psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:alive=False
    except psutil.AccessDenied:alive=None
    terminal={'needs_review','failed','stopped','finished','budget_complete','validation_target_met'}
    if phase not in terminal and alive is False:
        return dict(phase='process_exited',training=False,label='LEARNING STOPPED - controller process exited')
    labels=dict(needs_review='LEARNING STOPPED - no validation improvement; review required',
                failed='LEARNING STOPPED - controller error',stopped='LEARNING STOPPED - stop requested',
                finished='LEARNING FINISHED',budget_complete='LEARNING STOPPED - round budget completed',
                validation_target_met='LEARNING STOPPED - validation target met')
    study_labels=dict(validating_expert='EXPERT COLLECTION - PPO updates paused',
        dagger_collection='DAgger expert queries - PPO updates paused',
        bc_training='BC SUPERVISED TRAINING - previous PPO frames shown',
        dagger_bc_training='DAgger SUPERVISED TRAINING - previous PPO frames shown',
        common_comparison='COMMON COMPARISON - PPO updates paused')
    if phase in study_labels:label=study_labels[phase]
    elif phase=='training':label=f"TRAINING - round {state.get('active_round','?')}"
    elif phase.startswith('validating') or phase=='final_evaluation':
        label='VALIDATING - model updates paused'
        progress=Path(root)/'evaluation_progress.json'
        if progress.exists():
            measured=json.loads(progress.read_text())
            label=f"VALIDATING {measured['completed']}/{measured['total']} | {measured['workers']} workers - updates paused"
    else:label=labels.get(phase,f'CONTROLLER: {phase}')
    if state.get('profile_name'):label+=' | '+state['profile_name']
    return dict(phase=phase,training=phase=='training' and alive is True,label=label)


def wait_for_run(path,timeout=300.):
    root=Path(path)
    # Viewers can start before even the launcher's job/status file exists.
    # Always wait for a complete initial bundle, for controllers and direct runs.
    deadline=time.monotonic()+timeout;announced=False
    while True:
        current=resolve_run(root)
        # Metadata is saved after config, avoiding reads of a partially written config.
        if (current/'initial/metadata.json').exists():return current
        state=json.loads((root/'auto_status.json').read_text()) if (root/'auto_status.json').exists() else dict(phase='starting')
        if state['phase'] in ('failed','stopped','needs_review','finished','budget_complete'):
            raise RuntimeError(f"Controller {state['phase']}; no initialized training round to display")
        if time.monotonic()>=deadline:raise TimeoutError('No initialized training round before viewer timeout')
        if not announced:print('Waiting for baseline assessment and the first initialized training round...',flush=True);announced=True
        time.sleep(.25)


class LineTail:
    def __init__(self,path):self.path=Path(path);self.file=None
    def read(self):
        if self.file is None:
            if not self.path.exists():return []
            self.file=self.path.open()
        result=[]
        while True:
            position=self.file.tell();line=self.file.readline()
            if not line or not line.endswith('\n'):
                self.file.seek(position);break
            result.append(line)
        return result
    def close(self):
        if self.file is not None:self.file.close()


class TrainingReplay:
    def __init__(self,run,env_id=0):
        self.run=Path(run);self.config=load_config(self.run/'initial/config.yaml')
        self.env_id=env_id
        if not 0<=env_id<int(self.config['training'].get('num_envs',1)):
            raise ValueError('Unknown parallel environment index')
        if self.config['perception']['source']!='truth':
            raise ValueError('Training-log state reconstruction currently supports truth-input runs only')
        directory=self.run if env_id==0 else self.run/'workers'/f'env_{env_id:03d}'
        self.actions=LineTail(directory/'reward_terms.csv');self.starts=LineTail(directory/'start_states.jsonl')
        self.header=None;self.rows=deque(maxlen=3200);self.episodes=deque(maxlen=64)
        factory=ParkingEnv
        if self.config.get('generalization_training') and self.config.get('boundary_clearance_training'):
            from .generalization_env import GeneralizationParkingEnv
            factory=GeneralizationParkingEnv
        if self.config.get('multimap_training'):
            from .multimap_env import MultiMapParkingEnv
            factory=MultiMapParkingEnv
        self.env=factory(self.config);self.cursor=0;self.current=None;self.info=None
        self.max_verified_error=0.;self.slow=None;self.slow_index=0
        self.logged_state_mode=False

    def poll(self):
        for line in self.actions.read():
            values=next(csv.reader([line]))
            if self.header is None:self.header=values;continue
            if len(values)!=len(self.header):raise ValueError('Malformed training action row')
            row=dict(zip(self.header,values));row['step']=int(row['step']);self.rows.append(row)
        for line in self.starts.read():self.episodes.append(json.loads(line))

    def reset_episode(self,start):
        index=next(i for i,b in enumerate(self.config['layout']['bays']) if str(b['id'])==str(start['target_id']))
        state=dict(start['state'])
        recorded_guard=bool(self.config.get('generalization_training') or self.config['training'].get('persistent_session'))
        # The ordinary renderer's initialization schema predates measured P.
        # A D placeholder initializes static geometry only; restore the exact
        # recorded state before displaying anything. Never simulate this run.
        if recorded_guard and state['gear']==0:state['gear']=1
        options={'state':state,'bay_index':index,'start_kind':start['start_kind']}
        if 'map_key'in start:options['map_key']=start['map_key']
        if 'sampled_curriculum_stage'in start:options['curriculum_stage']=start['sampled_curriculum_stage']
        self.env.reset(seed=0,options=options)
        if recorded_guard:
            self.env.state=State(**start['state']);self.env.initial_state=dict(start['state'])
            self.env.estimate=self.env.provider.read(self.env)
        self.current=start;self.cursor=start['step']-1
        self.info=None;self.logged_state_mode=False

    def step_row(self,row):
        if row['step']!=self.cursor+1:raise ValueError('Missing training action: cannot verify reconstructed state')
        if self.config.get('generalization_training') or self.config['training'].get('persistent_session'):
            # Guard timing is randomized and not reconstructible from actions
            # alone. Show measured training frames, including on R replay.
            self.load_recorded_row(row)
            return
        _,_,_,_,info=self.env.step([float(row['action_steer']),float(row['action_speed'])])
        observed=np.array([float(row['actual_speed']),float(row['actual_steer']),float(row['actual_gear'])])
        reconstructed=np.array([self.env.state.speed,self.env.state.steer,self.env.state.gear])
        if 'actual_x' in row:
            observed=np.r_[observed,[float(row[k]) for k in ('actual_x','actual_y','actual_yaw')]]
            reconstructed=np.r_[reconstructed,self.env.state.pose()]
        error=float(np.max(np.abs(observed-reconstructed)))
        self.max_verified_error=max(self.max_verified_error,error)
        if error>1e-6 or info['reason']!=row['reason']:
            raise ValueError('Training replay mismatch; refusing to display an unverified trajectory')
        self.cursor=row['step'];self.info=info

    def load_recorded_row(self,row):
        if row.get('target_id',str(self.current['target_id']))!=str(self.current['target_id']):
            raise ValueError('Recorded training target differs from episode')
        values={name:float(row[key]) for name,key in
            [('x','actual_x'),('y','actual_y'),('yaw','actual_yaw'),('speed','actual_speed'),('steer','actual_steer')]}
        gear=float(row['actual_gear'])
        if not np.isfinite([*values.values(),gear,float(row['elapsed'])]).all() or gear not in (-1.,0.,1.):
            raise ValueError('Invalid recorded training state')
        self.env.state=State(**values,gear=int(gear))
        self.env.elapsed=float(row['elapsed']);self.env.actuator.switches=int(row['gear_switches'])
        self.env.line_contact_seconds=float(row['line_contact_seconds']);self.env.line_crossings=int(row['line_crossings'])
        self.env.line_hit_ids=json.loads(row['line_hit_ids'])
        self.env.center_metrics=self.env.centering.measure(footprint(self.env.state,self.env.c))
        self.env.done=row['reason']!='running';self.cursor=row['step'];self.info={'reason':row['reason']}
        if self.env.entry_rule:self.env.entry_complete=row['entry_complete']=='True'
        self.env.estimate=self.env.provider.read(self.env)
        self.logged_state_mode=True

    def follow(self,logged_state=False):
        if not self.rows:return False
        latest=self.rows[-1]['step'];earliest=self.rows[0]['step']
        eligible=[s for s in self.episodes if earliest<=s['step']<=latest]
        if not eligible:return False
        start=eligible[-1]
        if self.current is None or self.current['step']!=start['step'] or self.slow is not None:
            self.slow=None;self.reset_episode(start)
        if logged_state and {'actual_x','line_contact_seconds','line_crossings','line_hit_ids'}<=self.rows[-1].keys():
            row=self.rows[-1]
            if row.get('target_id',str(start['target_id']))!=str(start['target_id']):return False
            self.load_recorded_row(row);return True
        for row in self.rows:
            if row['step']>self.cursor:
                if self.info is not None and self.info['reason']!='running':break
                self.step_row(row)
        return True

    def capture_slow_replay(self, start_kinds=None):
        if not self.rows:return False
        earliest=self.rows[0]['step'];latest=self.rows[-1]['step']
        starts=[s for s in self.episodes if earliest<=s['step']<=latest]
        for start in sorted(starts,key=lambda s:(s.get('parking_style')=='parallel',s['start_kind']=='aisle',s['step']),reverse=True):
            if start_kinds is not None and (start['start_kind'] not in start_kinds or start.get('continued_from_previous_round')):
                continue
            following=[s['step'] for s in starts if s['step']>start['step']]
            end=min(following)-1 if following else latest
            rows=[dict(row) for row in self.rows if start['step']<=row['step']<=end]
            if rows and rows[-1]['reason']!='running':
                self.reset_episode(dict(start));self.slow=rows;self.slow_index=0;return True
        return False

    def advance_slow(self):
        if self.slow is not None and self.slow_index<len(self.slow):
            self.step_row(self.slow[self.slow_index]);self.slow_index+=1

    def close(self,close_display=True):
        self.actions.close();self.starts.close()
        if close_display:self.env.render_mode='human'
        self.env.close()


def main():
    import argparse
    import pygame
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    parser.add_argument('--check-only',action='store_true');parser.add_argument('--max-frames',type=int)
    parser.add_argument('--ready-file');parser.add_argument('--wait-seconds',type=float,default=300.)
    parser.add_argument('--env',type=int,default=0,help='Parallel environment to display (default: 0)')
    args=parser.parse_args()
    replay=TrainingReplay(wait_for_run(args.run,args.wait_seconds),args.env);frames=0;paused=False;follow=True
    try:
        replay.poll()
        if args.check_only:
            if not replay.follow():raise RuntimeError('No complete initial state/action pair available yet')
            print(json.dumps(dict(step=replay.cursor,target=replay.current['target_id'],
                        start_kind=replay.current['start_kind'],max_verified_error=replay.max_verified_error)))
            return
        if (replay.run/'benchmark.json').exists() and not (Path(args.run)/'auto_status.json').exists():
            follow=not replay.capture_slow_replay()
        status={};next_status=0.
        pygame.display.init();running=True
        while running:
            latest=resolve_run(args.run)
            if latest!=replay.run and (latest/'initial/metadata.json').exists():
                replay.close();replay=TrainingReplay(latest,args.env);follow=True
                pygame.display.init()
            for event in pygame.event.get():
                if event.type==pygame.QUIT:running=False
                elif event.type==pygame.KEYDOWN:
                    if event.key==pygame.K_ESCAPE:running=False
                    elif event.key==pygame.K_p:paused=not paused
                    elif event.key==pygame.K_r:
                        if replay.capture_slow_replay():follow=False
                    elif event.key==pygame.K_v:follow=True
                    elif event.key==pygame.K_m:replay.env.full_map_view=not replay.env.full_map_view
            if not running:break
            replay.poll()
            if not paused:
                if follow:replay.follow(logged_state=True)
                else:replay.advance_slow()
            if replay.current is None:
                pygame.time.wait(100);continue
            replay.env.render_mode='human';replay.env.render();replay.env.render_mode=None
            if time.monotonic()>=next_status:
                status=learner_status(args.run,replay.run);next_status=time.monotonic()+1.
            pygame.display.set_caption(f"Parking log view | {status['label']} | R: replay | V: latest | ESC: close")
            font=pygame.font.Font(None,25)
            mode='LATEST TRAINING LOG (sampled frames)' if follow else 'RECORDED TRAINING EPISODE (real-time replay)'
            if follow and replay.logged_state_mode:mode='LATEST RECORDED STATE (sampled training frames)'
            if follow and status['phase'] in ('needs_review','stopped','failed','finished','budget_complete','process_exited'):
                mode='LAST TRAINING LOG - NO NEW LEARNING'
            if paused:mode+=' - VIEW PAUSED'
            display_step=int(replay.rows[-1].get('global_step',replay.cursor)) if replay.rows and follow else replay.cursor
            suffix=f' | env {args.env}' if replay.config['training'].get('num_envs',1)>1 else ''
            lines=[f'{mode} | {replay.run.name} | step {display_step:,}{suffix}',
                   status['label'],
                   'R: Replay latest completed episode   V: Latest   P: Pause view   M: Map   ESC: Close view']
            for i,line in enumerate(lines):
                color=(255,100,100) if i==1 and status['training'] is False else (240,235,140)
                replay.env.screen.blit(font.render(line,True,color),(15,710+i*27))
            pygame.display.flip();frames+=1
            if args.ready_file and frames==1:
                Path(args.ready_file).write_text(json.dumps(dict(window_created=True,step=replay.cursor,
                     target=replay.current['target_id'],max_verified_error=None if replay.logged_state_mode else replay.max_verified_error,
                     display_driver=pygame.display.get_driver(),mode='latest_recorded_state' if replay.logged_state_mode else 'latest_log' if follow else 'recorded_episode',
                     learner_status=status))+'\n')
            if args.max_frames is not None and frames>=args.max_frames:break
    finally:replay.close()


if __name__=='__main__':main()
