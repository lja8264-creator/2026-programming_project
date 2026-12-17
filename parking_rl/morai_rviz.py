"""Dedicated RViz bay picking and serialized validated parking jobs.

The road /goal_pose topic is never subscribed or published here. Clicked arrow
orientation is ignored: the surveyed bay defines the frozen policy goal angle.
"""
import argparse
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np
from .env import load_config
from .geometry import rotation
from .morai_targets import DEFAULT_CATALOG,read_catalog
from .ppo_setup import SETUP_CATALOG
from .policy_deployment import DEFAULT_PPO_BUNDLE,DEFAULT_PPO_CONFIG


class BayPicker:
    @classmethod
    def from_policy_config(cls,path):
        """Mapped target whitelist, independent of the retired handoff grids."""
        from shapely.geometry import Polygon
        obj=cls.__new__(cls);obj.config=load_config(path);layout=obj.config['layout']
        ids=obj.config.get('direct_ppo',{}).get('target_ids')
        if not ids:raise ValueError('PPO policy must declare its mapped target IDs')
        obj.bays={b['id']:b for b in layout['bays']}
        obj.groups=[(r['map_id'],Polygon(r['polygon'])) for r in layout.get('map_catalog',{}).get('raw_records',[]) if r['kind']=='area_group']
        if len(set(ids))!=len(ids) or set(ids)-set(obj.bays):raise ValueError('Invalid PPO target whitelist')
        obj.specs={key:dict(scene_config=str(path)) for key in ids};obj.frame=layout['world_frame'];obj.polygons={}
        for key,bay in obj.bays.items():
            points=np.asarray(bay['polygon'])@rotation(layout['world_yaw']).T+layout['world_origin']
            obj.polygons[key]=Polygon(points)
        return obj

    def __init__(self,catalog):
        from shapely.geometry import Polygon
        self.specs=read_catalog(catalog)
        if not self.specs:raise ValueError('No validated parking bays')
        configs=[load_config(s['scene_config']) for s in self.specs.values()]
        self.config=configs[0];layout=self.config['layout'];self.frame=layout['world_frame']
        if any(c['layout']!=layout for c in configs):raise ValueError('RViz bays must share one surveyed layout')
        self.bays={b['id']:b for b in layout['bays']};self.polygons={}
        for key,b in self.bays.items():
            points=np.asarray(b['polygon'])@rotation(layout['world_yaw']).T+layout['world_origin']
            self.polygons[key]=Polygon(points)

    def pick(self,x,y,frame):
        from shapely.geometry import Point
        if frame!=self.frame:raise ValueError('RViz Fixed Frame must be '+self.frame)
        if not np.isfinite([x,y]).all():raise ValueError('Invalid click coordinates')
        matches=[key for key,p in self.polygons.items() if p.covers(Point(x,y))]
        if not matches:
            groups=[key for key,p in getattr(self,'groups',[]) if p.covers(Point(x,y))]
            if groups:raise ValueError('개별 칸 경계가 확인되지 않은 주차 구역: '+','.join(groups))
        if len(matches)!=1:raise ValueError('Click inside one parking bay, away from its boundary')
        key=matches[0]
        if self.polygons[key].boundary.distance(Point(x,y))<.08:raise ValueError('Click inside one parking bay, away from its boundary')
        if key not in self.specs:
            reason=self.bays[key].get('catalog_reason','did not pass its parking-policy checks (red bay)')
            raise ValueError(key+': '+reason)
        return key


def make_node(catalog,output,active=False,pick_only=False,ppo_only=False,ppo_config=DEFAULT_PPO_CONFIG,ppo_bundle=DEFAULT_PPO_BUNDLE,ppo_active=False):
    if ppo_active and (ppo_only or active or pick_only):raise ValueError('PPO active mode cannot use the legacy controller or preview flags')
    if ppo_only and (active or pick_only):raise ValueError('PPO-only currently supports offline preview only')
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
    from geometry_msgs.msg import PoseStamped,PointStamped,Point
    from visualization_msgs.msg import MarkerArray,Marker
    from nav_msgs.msg import Path as PathMsg
    from std_msgs.msg import String
    from vehicle_state_interface_msgs.msg import CmdAndPoseVel
    from .morai_live import command_processes
    # Older one-bay experiments keep their historical picker. New boundary-aware
    # policies declare all supported map targets without relying on 45D grids.
    direct_config=load_config(ppo_config) if ppo_only or ppo_active else None
    picker=BayPicker.from_policy_config(ppo_config) if direct_config and direct_config.get('direct_ppo',{}).get('target_ids') else BayPicker(catalog)
    root=Path(output)
    if root.exists():raise ValueError('Use a new RViz log directory')
    root.mkdir(parents=True)
    class ParkingRViz(Node):
        def __init__(self):
            super().__init__('parking_rl_rviz_selector');self.selected=None;self.child=None;self.logfile=None;self.phase=None;self.job=None;self.closed=False;self.state=None;self.state_rx=0.
            self.mode='ppo_active' if ppo_active else 'ppo_only_preview' if ppo_only else 'legacy_active' if active else 'pick_only' if pick_only else 'preview'
            latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.markers=self.create_publisher(MarkerArray,'/parking/rl_bays',latch)
            self.selection=self.create_publisher(String,'/parking/rl_selected_target',latch)
            self.status=self.create_publisher(String,'/parking/rl_selection_status',latch)
            self.path=self.create_publisher(PathMsg,'/parking/rl_path',latch)
            self.ppo_path=self.create_publisher(PathMsg,'/parking/rl_ppo_prediction',latch)
            self.create_subscription(PoseStamped,'/parking/rl_goal',lambda m:self.clicked(m.header,m.pose.position),10)
            self.create_subscription(PointStamped,'/parking/rl_clicked_point',lambda m:self.clicked(m.header,m.point),10)
            self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_state,QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
            self.create_timer(.1,self.poll);self.create_timer(1.,self.draw)
            self.post('WAIT_CLICK','RViz: 2D Goal Pose, click inside a cyan bay. mode='+self.mode);self.draw()
        def on_state(self,msg):self.state=msg;self.state_rx=time.monotonic()
        def post(self,status,message):
            data=dict(status=status,message=message,target_id=self.selected,mode=self.mode,stamp_sec=self.get_clock().now().nanoseconds/1e9)
            self.status.publish(String(data=json.dumps(data,ensure_ascii=False)));(root/'status.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
            self.get_logger().info(status+': '+message);self.last_status=status;self.last_message=message;self.draw()
        def draw(self):
            array=MarkerArray()
            for i,(key,polygon) in enumerate(picker.polygons.items()):
                m=Marker();m.header.frame_id=picker.frame;m.ns='rl_parking_bays';m.id=i;m.type=Marker.LINE_STRIP;m.pose.orientation.w=1.;m.scale.x=.12;m.color.a=1.
                if key==self.selected:m.color.g=1.
                elif key in picker.specs:m.color.g=.8;m.color.b=1.
                else:
                    m.color.r=1.;m.color.g=.15
                    if '통로' in picker.bays[key].get('catalog_reason',''):m.color.g=.6
                    elif '특수' in picker.bays[key].get('catalog_reason',''):m.color.r=.65;m.color.g=.4;m.color.b=.8
                m.points=[Point(x=float(x),y=float(y),z=.2) for x,y in polygon.exterior.coords];array.markers.append(m)
                text=Marker();text.header=m.header;text.ns='rl_parking_labels';text.id=i;text.type=Marker.TEXT_VIEW_FACING;text.pose.orientation.w=1.
                text.pose.position.x=polygon.centroid.x;text.pose.position.y=polygon.centroid.y;text.pose.position.z=.8;text.scale.z=.55;text.color=m.color
                label=picker.bays[key].get('display_name',key.replace('angled_',''))
                if key not in picker.specs:
                    reason=picker.bays[key].get('catalog_reason','선택 제외')
                    label+=' [통로?]' if '통로' in reason else ' [특수]' if '특수' in reason else ' [규격]' if '차체' in reason else ' [제외]'
                elif picker.bays[key].get('parking_style')=='parallel':label+=' 측면'
                text.text=label+(' SELECTED' if key==self.selected else '');array.markers.append(text)
            for i,(key,polygon) in enumerate(getattr(picker,'groups',[])):
                m=Marker();m.header.frame_id=picker.frame;m.ns='rl_parking_area_groups';m.id=i;m.type=Marker.LINE_STRIP;m.pose.orientation.w=1.;m.scale.x=.045
                m.color.r=m.color.g=m.color.b=.6;m.color.a=.55
                m.points=[Point(x=float(x),y=float(y),z=.12) for x,y in polygon.exterior.coords];array.markers.append(m)
            status=Marker();status.header.frame_id=picker.frame;status.ns='rl_parking_status';status.id=0;status.type=Marker.TEXT_VIEW_FACING;status.pose.orientation.w=1.
            status.pose.position.x=float(picker.config['layout']['world_origin'][0]);status.pose.position.y=float(picker.config['layout']['world_origin'][1])+12.;status.pose.position.z=1.
            status.scale.z=.7;status.color.r=status.color.g=status.color.b=status.color.a=1.
            status.text=getattr(self,'last_status','WAIT_CLICK')+' / '+(self.selected or 'no target')+' / '+self.mode+'\n'+getattr(self,'last_message','')[:100]
            array.markers.append(status);self.markers.publish(array)
        def clicked(self,header,point):
            # Never queue or retarget a moving/active parking job.
            if self.child is not None or any(any(name in (p['cmdline'] or []) for name in ('parking_rl.morai_live','parking_rl.direct_session')) for p in command_processes().values()):
                self.post('BUSY','주차 실행 중에는 목표를 바꾸지 않습니다. 완료/정지 후 다시 클릭하세요.');return
            try:
                now=self.get_clock().now().nanoseconds/1e9;stamp=header.stamp.sec+header.stamp.nanosec/1e9
                if not 0<=now-stamp<=2.:raise ValueError('Stale RViz click; click again')
                key=picker.pick(point.x,point.y,header.frame_id)
                if not pick_only and (self.state is None or time.monotonic()-self.state_rx>.3 or self.state.status!=1 or self.state.map_id!=1 or not math.isfinite(self.state.twist.linear.x) or abs(self.state.twist.linear.x)>.025):
                    raise ValueError('차량 상태가 없거나 이동 중입니다. 정차 후 다시 클릭하세요.')
            except ValueError as exc:
                self.selected=None;self.selection.publish(String(data=json.dumps(dict(valid=False,target_id=None))))
                self.post('REJECTED',str(exc));return
            self.clear_paths()
            self.selected=key;self.selection.publish(String(data=json.dumps(dict(valid=True,target_id=key,frame_id=picker.frame,map_id=1,stamp_sec=now))))
            self.post('SELECTED',key+' selected from RViz. Map orientation is used.')
            if pick_only:return
            self.job=root/f'click_{time.monotonic_ns()}';self.job.mkdir();self.spawn('capture',[sys.executable,'rear_parking/tools/capture_rviz_parking.py','--seconds','6','--with-obstacles','--output',str(self.job/'snapshot.json')]+(['--until-ready'] if ppo_active else []))
        def spawn(self,phase,args):
            self.phase=phase;self.logfile=(self.job/(phase+'.log')).open('w')
            self.child=subprocess.Popen(args,cwd=Path(__file__).resolve().parents[3],stdout=self.logfile,stderr=subprocess.STDOUT)
            self.post('PREPARING' if 'parking_rl.direct_session' in args else phase.upper(),self.selected+' / '+('모델 1회 로딩·실제 입력 확인' if 'parking_rl.direct_session' in args else phase))
        def poll(self):
            if self.child is None:return
            if self.child.poll() is None:
                if self.phase=='active' and getattr(self,'last_status','')=='PREPARING' and (self.job/'active/live/latest.json').exists():
                    details=json.loads((self.job/'active/prepared/report.json').read_text())
                    self.post('ACTIVE',self.selected+f" / PPO {details.get('policy_input_count','?')}입력 · {details.get('policy_training_timesteps','?')} step · {details.get('policy_label','explicit_bundle')}")
                return
            code=self.child.returncode;self.child=None;self.logfile.close();self.logfile=None
            if self.closed:return
            if code:
                reason=f'{self.phase} failed; see {self.job}'
                for path in [self.job/'selection/selection.json',self.job/self.phase/'summary.json']:
                    if path.exists():
                        data=json.loads(path.read_text());detail=data.get('error') or data.get('fault') or (data['attempts'][-1].get('reason') if data.get('attempts') else None)
                        if detail:reason=detail
                        elif data.get('result'):reason=str(data['result'])
                self.post('BLOCKED',str(reason));return
            if self.phase=='capture' and ppo_active:
                self.spawn('active',[sys.executable,'-m','parking_rl.direct_session','--config',str(ppo_config),'--bundle',str(ppo_bundle),'--target',self.selected,'--snapshot',str(self.job/'snapshot.json'),'--output',str(self.job/'active'),'--active','--seconds','200'])
            elif self.phase=='ppo_prepare':
                self.report=str(self.job/'ppo_prepare/report.json');self.trajectory=str(self.job/'ppo_prepare/trajectory.json');self.draw_path()
                self.spawn('shadow',[sys.executable,'-m','parking_rl.morai_live','--report',self.report,'--trajectory',self.trajectory,'--seconds','4','--output',str(self.job/'shadow')])
            elif self.phase=='capture' and ppo_only:
                self.spawn('ppo_preview',[sys.executable,'-m','parking_rl.direct_ppo','preview','--config',str(ppo_config),'--bundle',str(ppo_bundle),'--target',self.selected,'--snapshot',str(self.job/'snapshot.json'),'--output',str(self.job/'ppo_preview')])
            elif self.phase=='ppo_preview':
                result=json.loads((self.job/'ppo_preview/preview.json').read_text());self.trajectory=result['trajectory'];self.draw_path()
                self.post('PPO_PREVIEW_OK' if result['success'] else 'PPO_PREVIEW_FAILED','PPO 단독 2D 예상: '+result['reason']+' / 실제 차량 구동 없음')
            elif self.phase=='capture':
                self.spawn('validation',[sys.executable,'-m','parking_rl.morai_target_select','--catalog',str(catalog),'--target',self.selected,'--snapshot',str(self.job/'snapshot.json'),'--output',str(self.job/'selection')])
            elif self.phase=='validation':
                result=json.loads((self.job/'selection/selection.json').read_text())
                if result['status']=='already_parked':self.post('PARKED','이미 선택한 칸에 주차되어 있습니다.');return
                self.report=result['report'];self.trajectory=result['trajectory'];self.draw_path()
                self.spawn('shadow',[sys.executable,'-m','parking_rl.morai_live','--report',self.report,'--trajectory',self.trajectory,'--seconds','4','--output',str(self.job/'shadow')])
            elif self.phase=='shadow':
                if active or ppo_active:self.spawn('active',[sys.executable,'-m','parking_rl.morai_live','--active','--report',self.report,'--trajectory',self.trajectory,'--seconds','200','--output',str(self.job/'active')])
                else:self.post('PREVIEW_READY','경로 검증 완료. 미리보기 모드이므로 차량 명령은 보내지 않습니다.')
            elif self.phase=='active':self.post('FINISHED',json.loads((self.job/'active/summary.json').read_text())['result'])
        def clear_paths(self):
            # A failed new request must not leave a previous job's latched route visible.
            for publisher in (self.path,self.ppo_path):
                message=PathMsg();message.header.frame_id=picker.frame
                message.header.stamp=self.get_clock().now().to_msg()
                publisher.publish(message)

        def draw_path(self):
            record=json.loads(Path(self.trajectory).read_text());layout=record['config']['layout'];msg=PathMsg();msg.header.frame_id=picker.frame;msg.header.stamp=self.get_clock().now().to_msg();ppo=PathMsg();ppo.header=msg.header
            for step in record['steps']:
                if step.get('inference_only'):continue
                s=step['state'];xy=np.array([s['x'],s['y']])@rotation(layout['world_yaw']).T+layout['world_origin'];yaw=s['yaw']+layout['world_yaw'];p=PoseStamped();p.header=msg.header;p.pose.position.x=float(xy[0]);p.pose.position.y=float(xy[1]);p.pose.position.z=.2;p.pose.orientation.z=math.sin(yaw/2);p.pose.orientation.w=math.cos(yaw/2)
                (ppo if step.get('controller')=='ppo' else msg).poses.append(p)
            self.path.publish(msg);self.ppo_path.publish(ppo)
        def close(self):
            self.closed=True
            if self.child is not None and self.child.poll() is None:
                # Signal only the directly owned child. In active mode this is
                # the MORAI parent, leaving its independent braking sender alive.
                self.child.send_signal(signal.SIGINT)
                try:self.child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    self.child.kill();self.child.wait();self.get_logger().error('Child forced to exit; independent sender must handle parent EOF')
            if self.logfile is not None:self.logfile.close()
            self.destroy_node()
    return ParkingRViz()


def cli_mode(active=False,ppo_active=False,ppo_only=False,pick_only=False,legacy_active=False):
    if legacy_active:
        if active or ppo_active or ppo_only or pick_only:raise ValueError('Legacy mode must be selected alone')
        return 'legacy_active'
    drive=active or ppo_active
    if pick_only and (drive or ppo_only):raise ValueError('Picking cannot be combined with driving or preview')
    if drive and ppo_only:raise ValueError('PPO preview and driving are mutually exclusive')
    return 'pick_only' if pick_only else 'ppo_active' if drive else 'ppo_only_preview'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',default=SETUP_CATALOG);p.add_argument('--output',required=True);p.add_argument('--active',action='store_true');p.add_argument('--pick-only',action='store_true');p.add_argument('--seconds',type=float)
    p.add_argument('--ppo-active',action='store_true',help='Guarded MORAI attempt with the frozen latest PPO only; experimental, success not guaranteed')
    p.add_argument('--ppo-only',action='store_true',help='Preview PPO from the captured start; no geometric planner and no vehicle actuation')
    p.add_argument('--ppo-config',default=DEFAULT_PPO_CONFIG)
    p.add_argument('--ppo-bundle',default=DEFAULT_PPO_BUNDLE)
    p.add_argument('--legacy-active',action='store_true',help='Explicitly opt into the historical geometric positioning controller')
    a=p.parse_args()
    try:mode=cli_mode(a.active,a.ppo_active,a.ppo_only,a.pick_only,a.legacy_active)
    except ValueError as exc:p.error(str(exc))
    a.active=mode=='legacy_active';a.ppo_active=mode=='ppo_active';a.ppo_only=mode=='ppo_only_preview'
    import fcntl,rclpy
    lease=Path('/tmp/morai_parking_rviz_selector.lock').open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rclpy.init();node=None
    try:
        node=make_node(a.catalog,a.output,a.active,a.pick_only,a.ppo_only,a.ppo_config,a.ppo_bundle,a.ppo_active);end=time.monotonic()+a.seconds if a.seconds else float('inf')
        while rclpy.ok() and time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.1)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        if node is not None:node.close()
        if rclpy.ok():rclpy.shutdown()
        lease.close()


if __name__=='__main__':main()
