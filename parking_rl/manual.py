"""Interactive manual driving: retain terminal frame until an explicit restart."""
import copy
import json
from pathlib import Path
import shutil
import time
import numpy as np
from .env import ParkingEnv


class ManualSession:
    def __init__(self, config, stage, path, bay_id=None,start_mode=None):
        self.config=copy.deepcopy(config);self.config['simulation']['stage']=stage
        if start_mode is not None:self.config['simulation']['start_mode']=start_mode
        layout=self.config['layout']
        if layout.get('reference_bays'):
            layout['bays']=copy.deepcopy(layout['reference_bays'])
            p=np.concatenate([np.asarray(b['polygon']) for b in layout['bays']])
            bounds=self.config['simulation']['bounds']
            self.config['simulation']['bounds']=[min(bounds[0],float(p[:,0].min()-10)),max(bounds[1],float(p[:,0].max()+10)),
                                               min(bounds[2],float(p[:,1].min()-10)),max(bounds[3],float(p[:,1].max()+10))]
        eligible=self.config['simulation'].get('aisle_start',{}).get('target_ids')
        if self.config['simulation'].get('start_mode') in ('aisle','mixed_aisle') and eligible:
            layout['bays']=[b for b in layout['bays'] if b['id'] in eligible]
            if not layout['bays']:raise ValueError('No eligible manual aisle targets')
        default=layout.get('target_id',layout['bays'][0]['id'])
        if not any(b['id']==default for b in layout['bays']):default=layout['bays'][0]['id']
        identifier=str(bay_id or default)
        matching=[i for i,b in enumerate(layout['bays']) if str(b['id'])==identifier]
        if not matching:raise ValueError(f'Unknown bay {identifier}; available: '+', '.join(str(b['id']) for b in layout['bays']))
        self.bay_index=matching[0]
        self.stage=stage;self.path=Path(path);self.seed=123
        self.env=ParkingEnv(self.config,render_mode='human')
        self.env.manual_hud={'paused':False,'reason':'running'}
        self.steps=[];self.initial=None;self.saved=False;self.reason='running'
        self.paused=False

    def reset(self):
        if self.initial is not None:self.save()
        self.steps=[];self.saved=False;self.reason='running';self.paused=False
        self.env.manual_hud.update(paused=False,reason='running')
        self.env.reset(seed=self.seed,options={'bay_index':self.bay_index});self.initial=self.env.initial_state

    def next_bay(self):
        self.save()
        self.bay_index=(self.bay_index+1)%len(self.config['layout']['bays'])
        self.reset()

    def new_start(self):
        self.save();self.seed+=1;self.reset()

    def save(self):
        if self.saved or self.initial is None:return
        self.path.parent.mkdir(parents=True,exist_ok=True)
        # Keep the previous user episode before updating the latest recording.
        if self.path.exists():
            history=self.path.parent/(self.path.stem+'_history');history.mkdir(exist_ok=True)
            shutil.copy2(self.path,history/f'{self.path.stem}_{time.time_ns()}.json')
        data=dict(format=1,config=self.config,seed=self.seed,options={'stage':self.stage,'bay_index':self.bay_index},
                  initial=self.initial,steps=self.steps,reason=self.reason)
        self.path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');self.saved=True

    def advance(self, action):
        if self.paused or self.env.done:
            self.env.render()
            return
        _,reward,terminated,truncated,info=self.env.step(action)
        self.steps.append(dict(action=np.asarray(action).tolist(),state=info['state'],
                               time=info['elapsed'],reward=reward,terms=info['reward_terms']))
        if terminated or truncated:
            self.reason=info['reason'];self.env.manual_hud['reason']=self.reason
            self.save();print(f'{self.reason.upper()} | R: restart, ESC: save and quit',flush=True)
            self.env.render()


def manual(config,stage,path,bay_id=None,start_mode=None):
    import pygame
    session=ManualSession(config,stage,path,bay_id,start_mode)
    try:
        session.reset()
        pygame.display.set_caption('Rear Parking - R: Restart | P: Pause | ESC: Save & Quit')
        print('UP forward, DOWN reverse, LEFT/RIGHT steer, SPACE stop; R retry, N new start, P pause, TAB next bay, M map, ESC save and quit',flush=True)
        running=True
        while running:
            for event in pygame.event.get():
                if event.type==pygame.QUIT:running=False
                elif event.type==pygame.KEYDOWN:
                    if event.key==pygame.K_ESCAPE:running=False
                    elif event.key==pygame.K_r:session.reset()
                    elif event.key==pygame.K_n:session.new_start()
                    elif event.key==pygame.K_TAB:session.next_bay()
                    elif event.key==pygame.K_m:session.env.full_map_view=not session.env.full_map_view
                    elif event.key==pygame.K_p:
                        session.paused=not session.paused
                        session.env.manual_hud['paused']=session.paused
            if not running:break
            keys=pygame.key.get_pressed()
            action=np.array([float(keys[pygame.K_LEFT])-float(keys[pygame.K_RIGHT]),
                             (float(keys[pygame.K_UP])-float(keys[pygame.K_DOWN]))*.65])
            if keys[pygame.K_SPACE]:action[1]=0.
            session.advance(action)
    except KeyboardInterrupt:
        pass
    finally:
        session.save();session.env.close()
