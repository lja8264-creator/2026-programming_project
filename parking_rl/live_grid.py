"""Independent training logs in one read-only Gymnasium window."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from .env import load_config
from .live_view import TrainingReplay,learner_status,resolve_run,wait_for_run
from .medium_starts import EDITABLE_TIERS

COLORS=((98,182,255),(80,218,179),(186,153,255),(255,188,104),(255,137,170),(192,221,100),(93,216,232),(239,215,133))
REASONS={'running':'진행 중','success':'주차 성공','timeout':'시간 초과','out_of_bounds':'영역 이탈','collision':'충돌','policy_stall':'무진전 정지 실패'}
TIERS = (
    ('전체', None), ('초급', {'entry_easy'}), ('초중급', {'entry_lower_middle'}),
    ('중급', {'entry_medium', 'entry_medium_boundary_recovery','entry_medium_manual'}), ('중상급', {'entry_upper_middle','entry_upper_middle_manual'}),
    ('고급', {'entry_hard','entry_hard_manual'}), ('평행 정렬 후진', {'entry_parallel_aligned'}),
)
TIER_NAMES = {kind: name for name, kinds in TIERS if kinds for kind in kinds}
TIER_NAMES['maneuver_replay'] = '중간 자세 연습'


class ReplayGrid:
    def __init__(self,run):
        self.run=Path(run);count=min(16,int(load_config(self.run/'initial/config.yaml')['training'].get('num_envs',1)))
        self.replays=[TrainingReplay(self.run,env_id=i) for i in range(count)]
        self.follow=[True]*count;self.paused=False;self.next_replay=0.
        self.tier=0;self.filtered_replay=False;self.repeat_at=None
        for replay in self.replays:replay.env.render_mode='rgb_array'

    def update(self,now=None):
        now=time.monotonic() if now is None else now
        slow_due=now>=self.next_replay
        for i,replay in enumerate(self.replays):
            replay.poll()
            if self.paused:continue
            if self.follow[i]:replay.follow(logged_state=True)
            elif slow_due:replay.advance_slow()
        if slow_due:self.next_replay=now+self.replays[0].config['simulation']['dt']
        if self.filtered_replay and not self.paused:
            playing=[r for i,r in enumerate(self.replays) if not self.follow[i]]
            if playing and all(r.slow_index==len(r.slow) for r in playing):
                if self.repeat_at is None:self.repeat_at=now+2.
                elif now>=self.repeat_at:
                    for r in playing:
                        r.reset_episode(r.current);r.slow_index=0
                    self.repeat_at=None

    def latest(self):
        self.follow=[True]*len(self.replays);self.paused=False;self.filtered_replay=False;self.repeat_at=None

    def visible_workers(self):
        kinds=TIERS[self.tier][1]
        if kinds is None:return list(range(len(self.replays)))
        return [i for i,r in enumerate(self.replays) if r.current and r.current['start_kind'] in kinds
                and (not self.filtered_replay or not self.follow[i])]

    def recorded(self):
        kinds=TIERS[self.tier][1]
        for i,replay in enumerate(self.replays):
            replay.poll()
            self.follow[i]=not replay.capture_slow_replay(kinds)
        self.filtered_replay=bool(kinds);self.repeat_at=None
        self.paused=False;self.next_replay=time.monotonic()
        return not all(self.follow)

    def toggle_map(self):
        for replay in self.replays:replay.env.full_map_view=not replay.env.full_map_view

    def snapshot(self):
        rows=[]
        for i,replay in enumerate(self.replays):
            ready=replay.current is not None
            row=dict(env_id=i,ready=ready,mode='latest_recorded_state' if self.follow[i] else 'recorded_episode')
            if ready:
                row.update(target=replay.current['target_id'],state=replay.env.state.to_dict(),local_step=replay.cursor,
                    global_step=int(replay.rows[-1].get('global_step',replay.cursor)) if self.follow[i] and replay.rows else None,
                    reason=(replay.info or {}).get('reason','running'))
                if replay.current.get('training_pool'):row['task_group']=replay.current['training_pool']
                for key in ('map_key','sampled_curriculum_stage','start_kind'):
                    if key in replay.current:row[key]=replay.current[key]
            rows.append(row)
        return rows

    def close(self):
        for replay in self.replays:replay.close(close_display=False)


class GridWindow:
    def __init__(self,size):
        import pygame
        self.pygame=pygame;pygame.display.init();pygame.font.init()
        self.screen=pygame.display.set_mode(size,pygame.RESIZABLE);self.cache={};self.tabs=[]
        self.editor_config=None;self.editor_button=None;self.editor_processes={};self.editable_tiers=[]
        font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
        path=str(font) if font.exists() else None
        self.title=pygame.font.Font(path,23);self.font=pygame.font.Font(path,18);self.small=pygame.font.Font(path,15)

    def text(self,value,position,color=(230,236,245),small=False):
        self.screen.blit((self.small if small else self.font).render(str(value),True,color),position)

    def editor_tier(self,grid):
        tier = {4:'upper_middle', 5:'hard'}.get(grid.tier,'medium')
        return tier if tier in self.editable_tiers else None

    def open_editor(self,tier,bay=None):
        process = self.editor_processes.get(tier)
        if tier in self.editable_tiers and (process is None or process.poll() is not None):
            command=[sys.executable,'-m','parking_rl.medium_start_editor','--config',str(self.editor_config),'--tier',tier]
            if bay:command.extend(['--bay',bay])
            self.editor_processes[tier]=subprocess.Popen(command)

    def draw(self,grid,status):
        pg=self.pygame;width,height=self.screen.get_size();self.screen.fill((17,23,32))
        self.screen.blit(self.title.render(f'PPO 주차 · {TIERS[grid.tier][0]}',True,(239,245,255)),(18,10))
        label=status['label']
        if grid.filtered_replay:
            self.text(f'{grid.run.name} 학습 주행 재생 · V 키로 실시간 보기',(18,45),(165,187,215))
        elif status['phase'] in ('validating_expert','dagger_collection','bc_training','dagger_bc_training','common_comparison'):
            self.text('전문가 시범 수집·모방학습·비교 단계 · 각 칸은 직전 PPO 학습 기록입니다.',(18,45),(255,208,125))
        elif status['phase'].startswith('validating'):
            message=('평가 중 · 진행 중인 주차 상태를 보존합니다. 평가 후 같은 시도를 이어갑니다.'
                if grid.replays[0].config['training'].get('persistent_session') else
                '검증 중 · 각 칸은 최근 학습 상태입니다. R 키로 각 환경의 최근 시도를 재생할 수 있어요.')
            self.text(message,(18,45),(255,208,125))
        elif status['training'] is False:self.text('학습이 정지되었습니다. 최근 기록을 표시합니다.',(18,45),(255,168,140))
        else:self.text('각 환경의 실제 학습 기록 · 파랑: 차량 / 초록: 목표 칸',(18,45),(165,187,215))
        self.text(label,(max(260,width-self.small.size(label)[0]-18),17),(170,209,246),small=True)
        self.tabs=[];left=14
        for n,(name,_) in enumerate(TIERS):
            caption=f'{n}  {name}';button=pg.Rect(left,76,self.small.size(caption)[0]+24,30)
            self.tabs.append(button);left=button.right+6
            pg.draw.rect(self.screen,(48,85,118) if n==grid.tier else (37,46,58),button,border_radius=5)
            self.text(caption,(button.x+12,button.y+3),small=True)
        self.editor_button=None
        tier = self.editor_tier(grid)
        if tier:
            self.editor_button=pg.Rect(left+5,76,145,30)
            pg.draw.rect(self.screen,(43,83,75),self.editor_button,border_radius=5)
            self.text(f'E  {EDITABLE_TIERS[tier]} 출발 편집',(left+16,79),small=True)
        gap=12;top=118;footer=38
        visible=grid.visible_workers();count=len(visible)
        columns=4 if count>4 else 2 if count>1 else 1;rows=max(1,math.ceil(count/columns))
        cell_w=(width-(columns+1)*gap)//columns;cell_h=(height-top-footer-gap*rows)//rows
        if not count:
            self.text('최근 기록에 이 단계의 완료 주행이 없습니다.' if grid.filtered_replay else
                      '지금 이 단계로 주행하는 환경이 없습니다. R 키로 최근 학습 주행을 볼 수 있어요.',
                      (24,top+30),(186,204,222))
        for slot,i in enumerate(visible):
            color=COLORS[i%len(COLORS)]
            x=gap+(slot%columns)*(cell_w+gap);y=top+(slot//columns)*(cell_h+gap)
            rect=pg.Rect(x,y,cell_w,cell_h)
            pg.draw.rect(self.screen,(26,35,47),rect,border_radius=9)
            pg.draw.rect(self.screen,color,rect,width=2,border_radius=9)
            self.text(f'환경 {i+1}',(x+13,y+8),color)
            if i>=len(grid.replays):
                self.text('실행되지 않은 환경',(x+14,y+45),(145,162,181));continue
            replay=grid.replays[i]
            if replay.current is None:
                self.text('첫 학습 기록을 기다리는 중…',(x+14,y+45));continue
            mode='최신 학습 기록' if grid.follow[i] else '최근 시도 재생'
            if grid.paused:mode+=' · 화면 일시정지'
            group={'ordinary':'일반','parallel_full':'전체','parallel_entry':'진입','parallel_finish':'정렬'}.get(replay.current.get('training_pool'))
            if 'sampled_curriculum_stage'in replay.current:
                group={0:'마무리',1:'자세 수정',2:'진입',3:'전체 기동'}.get(replay.current['sampled_curriculum_stage'])
            group=TIER_NAMES.get(replay.current['start_kind'],group)
            target=replay.current['target_id']
            if group and replay.current['start_kind'].endswith('_manual'):
                group=f'{group} 직접 설정'
            self.text(f'{group or "주행"} · {target}',(x+86,y+10),small=True)
            state=replay.env.state;gear='D' if state.gear==1 else 'R' if state.gear==-1 else 'P'
            self.text(f'{gear}  {abs(state.speed)*3.6:.2f} km/h   ·   조향 {math.degrees(state.steer):+.1f}°   ·   {replay.env.elapsed:.1f}초',
                      (x+13,y+38),(202,216,234),small=True)
            # Reuse the real Gym renderer offscreen. It never opens child windows.
            replay.env.render_mode='rgb_array'
            key=(str(grid.run),target,replay.current.get('map_key'),replay.cursor,replay.env.full_map_view,tuple(state.pose()),state.speed,state.steer)
            if self.cache.get(i,{}).get('key')!=key:
                replay.env.render()
                map_image=replay.env.screen.subsurface(pg.Rect(0,130,960,565)).copy()
                self.cache[i]=dict(key=key,image=map_image)
            image=self.cache[i]['image'];available=pg.Rect(x+8,y+66,cell_w-16,cell_h-100)
            factor=min(available.w/image.get_width(),available.h/image.get_height())
            size=(max(1,int(image.get_width()*factor)),max(1,int(image.get_height()*factor)))
            surface=pg.transform.smoothscale(image,size)
            self.screen.blit(surface,(available.centerx-size[0]//2,available.centery-size[1]//2))
            reason=(replay.info or {}).get('reason','running');color=(118,232,158) if reason=='success' else (183,198,218)
            step=int(replay.rows[-1].get('global_step',replay.cursor)) if grid.follow[i] and replay.rows else replay.cursor
            self.text(f'{REASONS.get(reason,reason)} · {mode} · {step:,}',(x+13,y+cell_h-27),color,small=True)
        self.text('0–6 단계 선택    R 선택 단계 재생    V 실시간    P 일시정지    M 전체 지도    ESC 닫기',(18,height-29),(181,199,221),small=True)
        pg.display.set_caption(f'PPO parking - {count} environments | {status["label"]}')
        pg.display.flip()


def replay_selection(grid, root):
    if grid.recorded() or not grid.tier or not (root/'latest_run.json').is_file():
        return grid
    # An episode can span rounds. Look for a complete recording when the
    # current round contains only a partial attempt or a different tier.
    kinds=TIERS[grid.tier][1]
    recent=sorted(root.glob('round_[0-9]*'),key=lambda p:int(p.name.split('_')[-1]),reverse=True)
    for run in recent[:8]:
        if run==grid.run or not (run/'benchmark.json').is_file():continue
        if not any(any(f'"{kind}"' in path.read_text() for kind in kinds)
                   for path in run.rglob('start_states.jsonl')):continue
        saved=ReplayGrid(run);saved.tier=grid.tier
        if saved.recorded():
            grid.close()
            return saved
        saved.close()
    return grid


def main():
    import pygame
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    parser.add_argument('--ready-file');parser.add_argument('--screenshot-file');parser.add_argument('--max-frames',type=int)
    parser.add_argument('--replay',action='store_true',help='Start by replaying recent recorded attempts')
    parser.add_argument('--tier',type=int,choices=range(len(TIERS)),default=0)
    editors=parser.add_mutually_exclusive_group()
    for tier in EDITABLE_TIERS:
        editors.add_argument('--edit-'+tier.replace('_','-'),nargs='?',const='',metavar='BAY',
                             help=f'Open the {tier.replace("_","-")} start editor')
    args=parser.parse_args();run=wait_for_run(args.run);grid=ReplayGrid(run)
    pygame.display.init();desktop=pygame.display.get_desktop_sizes()[0]
    window=GridWindow((min(1600,max(900,desktop[0]-64)),min(960,max(700,desktop[1]-100))))
    project_config=Path(args.run).resolve().parent/'config.yaml'
    if (Path(args.run)/'auto_status.json').is_file() and project_config.is_file():
        rule=load_config(project_config).get('multimap_training',{})
        window.editable_tiers=[tier for tier in EDITABLE_TIERS if rule.get(f'editable_{tier}_starts')]
        window.editor_config=project_config
    grid.tier=args.tier
    if args.replay:grid.update();grid=replay_selection(grid,Path(args.run))
    clock=pygame.time.Clock();frames=0;status={};next_status=0.;running=True;ready_written=False
    try:
        while running:
            latest=resolve_run(args.run)
            if latest!=grid.run and not grid.filtered_replay and (latest/'initial/metadata.json').exists():
                tier=grid.tier;grid.close();grid=ReplayGrid(latest);grid.tier=tier;window.cache.clear()
            for event in pygame.event.get():
                if event.type==pygame.QUIT:running=False
                elif event.type==pygame.MOUSEBUTTONDOWN and event.button==1:
                    if window.editor_button and window.editor_button.collidepoint(event.pos):
                        window.open_editor(window.editor_tier(grid))
                        continue
                    for tier,rect in enumerate(window.tabs):
                        if rect.collidepoint(event.pos):
                            grid.tier=tier;grid.latest()
                            break
                elif event.type==pygame.KEYDOWN:
                    if event.key==pygame.K_ESCAPE:running=False
                    elif event.key==pygame.K_e:window.open_editor(window.editor_tier(grid))
                    elif event.key==pygame.K_p:grid.paused=not grid.paused
                    elif pygame.K_0<=event.key<=pygame.K_6:
                        grid.tier=event.key-pygame.K_0;grid.latest()
                    elif event.key==pygame.K_r:grid=replay_selection(grid,Path(args.run));window.cache.clear()
                    elif event.key==pygame.K_v:grid.latest()
                    elif event.key==pygame.K_m:grid.toggle_map()
                elif event.type==pygame.VIDEORESIZE:
                    window.screen=pygame.display.set_mode((max(900,event.w),max(700,event.h)),pygame.RESIZABLE)
            if not running:break
            grid.update()
            if time.monotonic()>=next_status:
                status=learner_status(args.run,grid.run);next_status=time.monotonic()+1.
            window.draw(grid,status);frames+=1
            if not ready_written and all(row['ready'] for row in grid.snapshot()):
                if args.screenshot_file:pygame.image.save(window.screen,args.screenshot_file)
                if args.ready_file:
                    count=len(grid.replays);columns=4 if count>4 else 2 if count>1 else 1;rows=math.ceil(count/columns)
                    Path(args.ready_file).write_text(json.dumps(dict(window_created=True,layout=f'{columns}x{rows}',run=str(grid.run),
                        selected_tier=TIERS[grid.tier][0],visible_workers=grid.visible_workers(),filtered_replay=grid.filtered_replay,
                        size=list(window.screen.get_size()),environments=grid.snapshot(),learner_status=status),indent=2)+'\n')
                ready_written=True
                for tier in EDITABLE_TIERS:
                    bay=getattr(args,'edit_'+tier)
                    if bay is not None:window.open_editor(tier,bay)
            if args.max_frames is not None and frames>=args.max_frames:break
            clock.tick(8)
    finally:grid.close();pygame.display.quit()


if __name__=='__main__':main()
