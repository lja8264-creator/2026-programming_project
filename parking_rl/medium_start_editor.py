"""Place starts for an editable training tier on a parking layout."""
import argparse
import math
from pathlib import Path

import numpy as np

from .aisle_starts import entrance
from .env import load_config
from .geometry import box, rotation, wrap
from .medium_starts import EDITABLE_TIERS, medium_options, saved_starts, update_starts
from .model import State, footprint
from .multimap_env import MultiMapParkingEnv
from .paint import entrance_segment


def family(bay):
    if bay.get('parking_style') == 'parallel':
        return 'parallel'
    return 'angled' if bay['id'].startswith('angled_') else 'ordinary'


def opening_side(bay):
    if family(bay) != 'parallel':
        return 1.
    local = (entrance(bay) - [bay['x'], bay['y']]) @ rotation(bay['yaw'])
    return -1. if local[1] < 0 else 1.


def transfer_pose(state, source, target):
    local = (np.array([state['x'],state['y']]) - entrance(source)) @ rotation(source['yaw'])
    mirror = opening_side(source) * opening_side(target)
    local[1] *= mirror
    xy = entrance(target) + rotation(target['yaw']) @ local
    return dict(state, x=float(xy[0]), y=float(xy[1]),
                yaw=wrap(target['yaw'] + mirror*wrap(state['yaw']-source['yaw'])))


class MediumEditor:
    def __init__(self, config, tier='medium'):
        self.tier = tier
        self.label = EDITABLE_TIERS[tier]
        self.store = Path(config['multimap_training'][f'editable_{tier}_starts'])
        self.env = MultiMapParkingEnv(config)
        self.maps = [key for key,e in self.env.entries.items() if e['split']=='train']
        self.key = 'main'
        self.group = 'ordinary'
        self.index = self.targets()[0]
        self.message = ''
        self.load_bay()

    def targets(self):
        spec = self.env._read_map(self.key)
        return [i for i,b in enumerate(spec['layout']['bays'])
                if b['id'] in spec['target_ids'] and family(b)==self.group]

    @property
    def bay(self):
        return self.env._read_map(self.key)['layout']['bays'][self.index]

    def check(self, key, index, state):
        opts = dict(medium_options(index,state,self.tier),map_key=key,curriculum_stage=2)
        try:
            self.env.reset(seed=501,options=opts)
        except ValueError as error:
            if 'invalid/colliding/outside' not in str(error):
                raise
            return '차체가 주행 영역 밖이거나 장애물과 겹칩니다'
        return '이미 주차 완료 위치입니다' if self.env.parking_geometry() else ''

    def validate(self):
        self.problem = self.check(self.key,self.index,self.state)
        self.map_conflict = False
        self.overlap = None
        env = self.env
        if not self.problem:
            return
        if env._collision():
            self.problem = '차체가 장애물과 겹칩니다'
            return
        if not env.drivable or not env._outside():return
        region = env.drivable
        vehicle = region.shapely.Polygon(footprint(env.state,env.c))
        self.overlap = vehicle.difference(region.region)
        blocked = [key for key,poly in region.forbidden_bays if not key.startswith('unresolved_') and vehicle.intersects(poly)]
        if blocked:
            self.problem = f'차체가 다른 주차칸 {blocked[0]}에 걸칩니다'
            return
        unresolved = [(name,poly) for name,poly in region.forbidden_bays
                      if name.startswith('unresolved_') and vehicle.intersects(poly)]
        if unresolved and self.overlap.area > 0.:
            remaining = self.overlap.difference(region.shapely.union_all([poly for _,poly in unresolved]))
            if remaining.area < 1e-8:
                self.map_conflict = True
                key = unresolved[0][0].removeprefix('unresolved_')
                self.problem = f'지도 미확정 구역 {key} 겹침 {self.overlap.area:.2f}㎡ · 현재 학습 맵에서 제외된 위치'
                return
        if self.overlap.is_empty:
            self.problem = '차체가 주행 경계의 여유 거리 또는 맵 범위를 벗어납니다'
        else:
            self.problem = '차체 일부가 맵의 주행 가능 영역을 벗어납니다'

    def load_bay(self):
        saved = saved_starts(self.store).get(self.key,{}).get(self.bay['id'])
        if saved is not None:
            self.state = saved
            self.validate()
            self.message = '저장된 출발 자세'
        else:
            self.default_pose()

    def default_pose(self):
        if self.tier == 'medium':
            self.at_entrance()
            return
        self.env._install_map(self.key)
        anchor = self.env.valid_entry_starts.get((self.key,self.index,self.tier))
        # Validation resets the environment to a fixed seed. Keep the sampler's
        # sequence so a rejected example is followed by a different candidate.
        rng = self.env.map_rng
        for attempt in range(256):
            self.env.map_rng = rng
            options = anchor if attempt == 0 and anchor else self.env._entry_options(self.index,self.tier)
            self.state = dict(options['state'])
            self.validate()
            if not self.problem:
                self.message = f'{self.label} 출발 예시 · 위치를 정한 뒤 저장하세요'
                return

    def at_entrance(self):
        bay = self.bay
        xy = entrance(bay)
        turn = rotation(bay['yaw'])
        if self.group == 'parallel':
            side = opening_side(bay)
            xy = xy + turn @ [-(self.env.c['front']-self.env.c['rear'])/2, side*self.env.c['width']/2]
        else:
            xy = xy + turn @ [self.env.c['rear'],0.]
        self.state = State(float(xy[0]),float(xy[1]),bay['yaw'],gear=-1).to_dict()
        self.validate()
        self.message = '진입선 기준 초안 · 위치를 정한 뒤 저장하세요'

    def select(self, group=None, map_delta=0, bay_delta=0):
        self.key = self.maps[(self.maps.index(self.key)+map_delta)%len(self.maps)]
        self.group = group if group is not None else self.group
        ids = self.targets()
        self.index = ids[(ids.index(self.index)+bay_delta)%len(ids)] if bay_delta and self.index in ids else ids[0]
        self.load_bay()

    def move(self, xy=None, delta=None, angle=0.):
        pos = np.array([self.state['x'],self.state['y']]) if xy is None else xy
        if delta is not None:
            pos = pos + rotation(self.bay['yaw']) @ delta
        self.state.update(x=float(pos[0]), y=float(pos[1]), yaw=wrap(self.state['yaw']+math.radians(angle)))
        self.validate()
        self.message = '편집 중 · 저장하면 학습에 반영됩니다'

    def save(self, whole_family=False):
        if self.problem:
            self.message = '저장할 수 없습니다 · '+self.problem
            return
        edits = {(self.key,self.bay['id']):dict(self.state)}
        skipped = 0
        if whole_family:
            source = self.bay
            for key in self.maps:
                spec = self.env._read_map(key)
                for i,bay in enumerate(spec['layout']['bays']):
                    if family(bay)!=self.group or bay['id'] not in spec['target_ids'] or (key,bay['id']) in edits:
                        continue
                    state = transfer_pose(self.state,source,bay)
                    if self.check(key,i,state):
                        skipped += 1
                    else:
                        edits[key,bay['id']] = state
            self.validate()
        update_starts(self.store,edits)
        self.message = f'{len(edits)}개 칸 저장 · 해당 칸의 다음 {self.label} 주행부터 적용'
        if skipped:
            self.message += f' · 배치 불가 {skipped}개 제외'

    def restore(self):
        update_starts(self.store,{(self.key,self.bay['id']):None})
        self.default_pose()
        self.message = f'이 칸의 {self.label} 출발을 자동 샘플링으로 복원했습니다'


class EditorWindow:
    def __init__(self, editor):
        import pygame as pg
        self.pg = pg
        pg.display.init();pg.font.init()
        desktop = pg.display.get_desktop_sizes()[0]
        self.screen = pg.display.set_mode((min(1120,desktop[0]-40),min(780,desktop[1]-85)),pg.RESIZABLE)
        pg.display.set_caption(f'PPO 주차 · {editor.label} 출발 편집')
        font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
        self.font = pg.font.Font(font,16);self.title = pg.font.Font(font,24)
        self.editor = editor
        self.buttons = []

    def text(self,text,x,y,color=(226,235,245),large=False):
        self.screen.blit((self.title if large else self.font).render(text,True,color),(x,y))

    def button(self,x,y,label,action,selected=False):
        pg=self.pg
        rect=pg.Rect(x,y,self.font.size(label)[0]+22,34)
        pg.draw.rect(self.screen,(46,98,123) if selected else (43,55,70),rect,border_radius=5)
        self.text(label,x+11,y+4)
        self.buttons.append((rect,action))
        return rect.right+7

    def draw(self):
        pg=self.pg;e=self.editor;b=e.bay
        self.screen.fill((19,26,34));w,h=self.screen.get_size();self.buttons=[]
        self.text(f'{e.label} 출발 편집',18,8,large=True)
        self.text('노란 점은 뒤차축, 흰 화살표는 차의 앞쪽입니다.',18,47)
        x=16
        for label,group in [('일반','ordinary'),('사선','angled'),('평행','parallel')]:
            x=self.button(x,83,label,lambda g=group:e.select(group=g),e.group==group)
        x=self.button(x,83,'이전 맵',lambda:e.select(map_delta=-1))
        x=self.button(x,83,'다음 맵',lambda:e.select(map_delta=1))
        x=self.button(x,83,'이전 칸',lambda:e.select(bay_delta=-1))
        x=self.button(x,83,'다음 칸',lambda:e.select(bay_delta=1))
        self.text(f"{e.key}  /  {b['id']}",x+4,88)
        self.area=pg.Rect(16,128,w-32,max(140,h-274))
        self.center=entrance(b)
        self.turn=rotation(b['yaw'])
        # Hard starts can be farther along the aisle on either side of the entrance.
        view_width,view_height = (28,24) if e.tier=='hard' else (20,12)
        self.scale=min(self.area.width/view_width,self.area.height/view_height)
        def pix(pt):
            local=(np.asarray(pt)-self.center) @ self.turn
            return (round(self.area.centerx+local[0]*self.scale),round(self.area.centery-local[1]*self.scale))
        def fill_geometry(geom,color,holes=None):
            for part in e.env.drivable.shapely.get_parts(geom):
                if part.geom_type!='Polygon' or part.is_empty:continue
                pg.draw.polygon(self.screen,color,[pix(pt) for pt in part.exterior.coords])
                if holes:
                    for hole in part.interiors:
                        pg.draw.polygon(self.screen,holes,[pix(pt) for pt in hole.coords])
        self.screen.set_clip(self.area);pg.draw.rect(self.screen,(18,24,30),self.area)
        if e.env.drivable:
            fill_geometry(e.env.drivable.region,(40,56,63),(18,24,30))
            for key,poly in e.env.drivable.forbidden_bays:
                if key.startswith('unresolved_'):
                    fill_geometry(poly,(128,86,40))
        spec=e.env._read_map(e.key)
        for line in spec['layout'].get('paint_lines',[]):
            pg.draw.line(self.screen,(128,145,153) if line['kind']=='parking_paint' else (182,143,70),
                         *map(pix,line['points']),max(1,round(line['width']*self.scale)))
        for ob in e.env.obstacle_items:
            pg.draw.polygon(self.screen,(119,79,74),[pix(p) for p in box(ob)])
        pg.draw.polygon(self.screen,(103,170,135),[pix(p) for p in box(b)],2)
        a,z=entrance_segment(b);pg.draw.line(self.screen,(98,245,159),pix(a),pix(z),5)
        s=State(**e.state);p=s.pose()[:2]
        vehicle_color=(198,151,66) if e.map_conflict else (201,96,88) if e.problem else (65,140,207)
        pg.draw.polygon(self.screen,vehicle_color,[pix(v) for v in footprint(s,e.env.c)])
        if e.overlap is not None:
            fill_geometry(e.overlap,(255,204,96) if e.map_conflict else (255,123,113))
        pg.draw.line(self.screen,(229,244,248),pix(p),pix(p+rotation(s.yaw) @ [e.env.c['front']*.88,0]),4)
        pg.draw.circle(self.screen,(255,214,76),pix(p),6)
        # Keep the entrance visible even when the vehicle overlaps it.
        for pt in (a,z):pg.draw.circle(self.screen,(98,245,159),pix(pt),5)
        self.screen.set_clip(None)
        self.text('청회색  주행 가능     갈색  지도 미확정 구역',self.area.x+10,self.area.y+5,(225,215,194))
        y=self.area.bottom+5
        self.text(f"진입선  ●     차체 각도 {math.degrees(wrap(s.yaw-b['yaw'])):+.1f}°     기어 {'R' if s.gear==-1 else 'D'}",18,y,(125,231,171))
        self.text('지도 클릭 위치 지정  ·  방향키 10cm  ·  Q/E 또는 휠 1° 회전  ·  G 기어',18,y+25)
        x=self.button(16,y+55,'진입선에 놓기' if e.tier=='medium' else f'{e.label} 출발 예시',e.default_pose)
        x=self.button(x,y+55,'이 칸 저장',e.save,True)
        x=self.button(x,y+55,'같은 유형 전체 저장',lambda:e.save(True))
        self.button(x,y+55,'이 칸 자동 복원',e.restore)
        self.text(e.problem or e.message,18,y+93,(255,206,112) if e.map_conflict else (255,163,144) if e.problem else (176,217,236))
        pg.display.flip()

    def handle(self,event):
        pg=self.pg;e=self.editor
        if event.type == pg.MOUSEBUTTONDOWN and event.button==1:
            for rect,click in self.buttons:
                if rect.collidepoint(event.pos):
                    click();return
            if self.area.collidepoint(event.pos):
                x,y=event.pos
                e.move(xy=self.center+self.turn@np.array([(x-self.area.centerx)/self.scale,(self.area.centery-y)/self.scale]))
        elif event.type==pg.MOUSEWHEEL:e.move(angle=event.y)
        elif event.type==pg.KEYDOWN:
            delta={pg.K_LEFT:(-.1,0.), pg.K_RIGHT:(.1,0.),pg.K_UP:(0.,.1),pg.K_DOWN:(0.,-.1)}
            if event.key in delta:e.move(delta=delta[event.key])
            elif event.key in (pg.K_q,pg.K_e):e.move(angle=1. if event.key==pg.K_q else -1.)
            elif event.key==pg.K_g:
                e.state['gear'] *= -1;e.move()


def main():
    import pygame as pg
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--ready-file');parser.add_argument('--screenshot-file')
    parser.add_argument('--bay',help='Open a specified main-map training bay')
    parser.add_argument('--tier',choices=EDITABLE_TIERS,default='medium')
    args=parser.parse_args()
    editor=MediumEditor(load_config(args.config),args.tier)
    if args.bay:
        spec=editor.env._read_map(editor.key)
        if args.bay not in spec['target_ids']:parser.error('Unknown main-map training bay')
        editor.index=next(i for i,b in enumerate(spec['layout']['bays']) if b['id']==args.bay)
        editor.group=family(editor.bay);editor.load_bay()
    ui=EditorWindow(editor)
    try:
        ui.draw()
        if args.screenshot_file:pg.image.save(ui.screen,args.screenshot_file)
        if args.ready_file:Path(args.ready_file).write_text('ready\n')
        while True:
            event=pg.event.wait()
            if event.type==pg.QUIT or event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE:break
            if event.type==pg.VIDEORESIZE:
                ui.screen=pg.display.set_mode((max(800,event.w),max(550,event.h)),pg.RESIZABLE)
            ui.handle(event)
            if event.type!=pg.MOUSEMOTION:ui.draw()
    finally:
        editor.env.close();pg.display.quit()


if __name__=='__main__':main()
