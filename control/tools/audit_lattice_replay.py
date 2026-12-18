#!/usr/bin/env python3
"""Read-only ROS snapshot and deterministic lattice replay; never publishes.

capture: subscribe to domain already selected by caller, save complete messages,
node parameters, exact displayed geometry and independently replayable scan/TF.
replay: use saved input, current source implementation, and plot its result.
No actuator publishers, UDP packets, simulator relocation or ROS parameter writes.
"""
import argparse
from array import array
from dataclasses import fields
import json
import math
from pathlib import Path
import time
import numpy as np

COLORS={'RED':'#e83232','YELLOW':'#d6ab00','BLUE':'#1976e8'}

def plain(value):
    if isinstance(value,np.ndarray):return plain(value.tolist())
    if isinstance(value,np.generic):return plain(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list,array)):return [plain(v) for v in value]
    return value

def marker_states(markers):
    """Only actual ADD line strips in the candidate namespace are candidates."""
    result={}
    for m in markers.get('markers',[]):
        if m['ns']!='lattice_candidates' or m['action']!=0:continue
        c=m['color'];rgb=np.array([c['r'],c['g'],c['b']])
        state=min({'RED':(.95,.08,.08),'YELLOW':(1.,.9,0.),'BLUE':(.08,.4,1.)},
                  key=lambda k:np.linalg.norm(rgb-np.array({'RED':(.95,.08,.08),'YELLOW':(1.,.9,0.),'BLUE':(.08,.4,1.)}[k])))
        result[int(m['id'])]=state
    return result

def marker_audit(decision,markers):
    shown=marker_states(markers)
    expected={int(p['index']):p['state'] for p in decision.get('candidates',[])}
    return dict(expected=expected,displayed=shown,matches=expected==shown,
                mismatches=[i for i in sorted(set(expected)|set(shown)) if expected.get(i)!=shown.get(i)],
                note='Independent subscriptions: inspect marker/header times before interpreting a moving-scene mismatch.')

def capture(destination,seconds):
    import rclpy
    from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
    from rosidl_runtime_py.convert import message_to_ordereddict
    from std_msgs.msg import String
    from nav_msgs.msg import Path as RosPath,Odometry
    from visualization_msgs.msg import MarkerArray
    from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,LidarObstacles,TrackedObstacles,LocalPlan
    from rcl_interfaces.srv import ListParameters,GetParameters
    rclpy.init();node=rclpy.create_node('read_only_lattice_audit');seen={};history=[];events=[];received={};counts={};subs=[]
    latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    latest=QoSProfile(depth=5,reliability=ReliabilityPolicy.BEST_EFFORT)
    def receive(key,kind):
        def callback(msg):
            counts[key]=counts.get(key,0)+1;received[key]=time.time()
            seen[key]=json.loads(msg.data) if kind is String else dict(message_to_ordereddict(msg))
            if key=='odometry':
                history.append(seen[key]);history[:]=history[-256:]
            elif key in ('controller','execution','decision','safety_status'):
                events.append(dict(key=key,received_unix=received[key],data=seen[key]))
            elif key in ('raw','safety'):
                events.append(dict(key=key,received_unix=received[key],data=dict(header=seen[key]['header'],valid=seen[key]['valid'],object_count=len(seen[key]['objects']))))
        return callback
    topics=[(CmdAndPoseVel,'/vehicle/state','vehicle',latest),(Odometry,'/localization/kinematic_state','odometry',latest),
        (RoutePlan,'/planning/route','route',latch),(LidarObstacles,'/perception/lidar_obstacles','raw',latest),
        (TrackedObstacles,'/perception/planning_obstacles','tracked',latest),
        (TrackedObstacles,'/safety/current_obstacles','safety',latest),
        (String,'/planning/decision_status','decision',latch),(String,'/planning/execution_status','execution',latest),
        (MarkerArray,'/planning/lattice_candidates','markers',latch),
        (RosPath,'/planning/lattice_selected','selected',latch),(RosPath,'/planning/local_path','active',latest),
        (LocalPlan,'/planning/local_plan_candidate','candidate_plan',latest),
        (LocalPlan,'/planning/local_plan','active_plan',latest),
        (String,'/navigation/controller_status','controller',latch),(String,'/safety/status','safety_status',latest)]
    for kind,topic,key,qos in topics:subs.append(node.create_subscription(kind,topic,receive(key,kind),qos))
    list_client=node.create_client(ListParameters,'/lattice_inspector/list_parameters')
    get_client=node.create_client(GetParameters,'/lattice_inspector/get_parameters')
    future=None;names=[];parameters={};phase='list'
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        rclpy.spin_once(node,timeout_sec=.02)
        if future is None and list_client.service_is_ready():future=list_client.call_async(ListParameters.Request())
        if future is not None and future.done():
            if phase=='list':
                names=list(future.result().result.names);request=GetParameters.Request();request.names=names
                future=get_client.call_async(request);phase='get'
            elif phase=='get':
                for name,value in zip(names,future.result().values):
                    key={1:'bool_value',2:'integer_value',3:'double_value',4:'string_value',5:'byte_array_value',6:'bool_array_value',7:'integer_array_value',8:'double_array_value',9:'string_array_value'}.get(value.type)
                    if key:parameters[name]=getattr(value,key)
                phase='done'
    artifact=dict(format='lattice-audit-v1',captured_at_unix=time.time(),read_only=True,
                  counts=counts,last_received_unix=received,parameters=parameters,messages=seen,odometry_history=history,audit_events=events)
    if 'decision' in seen and 'markers' in seen:artifact['visual_consistency']=marker_audit(seen['decision'],seen['markers'])
    destination.write_text(json.dumps(plain(artifact),indent=2)+'\n')
    node.destroy_node();rclpy.shutdown()
    return artifact

def restore(cls,data):
    from rosidl_runtime_py.set_message import set_message_fields
    message=cls();set_message_fields(message,data);return message

def sampled_body_polygon_gap(xy,yaw,polygon,cfg):
    """Exact convex-polygon gap at each sampled pose, without any safety buffers.

    This diagnostic is NOT the swept collision predicate and must never select
    a path. Sampling and axis-wise configured pads remain separate evidence.
    """
    xy=np.asarray(xy);yaw=np.asarray(yaw);poly=np.asarray(polygon)
    forward=np.column_stack([np.cos(yaw),np.sin(yaw)]);left=np.column_stack([-np.sin(yaw),np.cos(yaw)])
    center=xy+forward*((cfg.front-cfg.rear)/2)
    longitudinal=(cfg.front+cfg.rear)/2
    body=np.stack([center+a*longitudinal*forward+b*cfg.half_width*left for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))],axis=1)
    edges=np.roll(poly,-1,axis=0)-poly;axes=np.column_stack([-edges[:,1],edges[:,0]])
    axes=axes[np.linalg.norm(axes,axis=1)>1e-9]
    if not len(axes):return float('nan')
    projection=poly@axes.T;ego=body@axes.T
    separate=np.any((ego.max(axis=1)<projection.min(axis=0))|(ego.min(axis=1)>projection.max(axis=0)),axis=1)
    for axis in (forward,left):
        occupied=poly@axis.T;ego=np.einsum('nvi,ni->nv',body,axis)
        separate|=(ego.max(axis=1)<occupied.min(axis=0))|(ego.min(axis=1)>occupied.max(axis=0))
    if not separate.all():return 0.
    def endpoint_to_segments(points,start,end):
        delta=end-start;relative=points[...,None,:]-start
        scale=np.sum(relative*delta,axis=-1)/np.maximum(np.sum(delta*delta,axis=-1),1e-20)
        offset=relative-np.clip(scale,0.,1.)[...,None]*delta
        return float(np.sqrt(np.min(np.sum(offset*offset,axis=-1))))
    result=endpoint_to_segments(body,poly,np.roll(poly,-1,axis=0))
    for rect in body:
        result=min(result,endpoint_to_segments(poly,rect,np.roll(rect,-1,axis=0)))
    return result


def candidate_diagnostics(result,objects,cfg,pose,validator=None):
    rows=[]
    for path in result['paths']:
        gaps=[]
        for ob in objects:
            poly=ob.get('polygon')
            if poly is None:
                c,s=math.cos(ob['yaw']),math.sin(ob['yaw']);rotation=np.array([[c,-s],[s,c]])
                poly=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*np.asarray(ob['size'])[:2]/2@rotation.T+np.asarray(ob['center'])[:2]
            gaps.append((sampled_body_polygon_gap(path['xy'],path['yaw'],poly,cfg),ob.get('id')))
        gap,ident=min(gaps,default=(float('inf'),None),key=lambda item:item[0])
        valid,why=(validator.validate(dict(path,global_follow=abs(path['offset_m'])<.1),pose,objects) if validator else (None,'NOT_REQUESTED'))
        rows.append(dict(index=path['index'],state=path['state'],score=path['score'],blocker_ids=path['blocking_obstacle_ids'],
            full_execution_valid=valid,full_execution_reason=why,sampled_physical_gap_m=gap,nearest_object_id=ident,
            ranking_clearance_lower_bound_m=path.get('clearance_lower_bound_m'),
            threshold_breakdown=dict(vehicle_margin_m=cfg.margin,sampling_axis_padding_m=None if getattr(cfg,'continuous_polygon_sweep',False) else cfg.step,
                static_polygon_sweep='continuous padded-body hull and bounded rotation/center arc' if getattr(cfg,'continuous_polygon_sweep',False) else 'sampled axis buffer',
                legacy_moving_or_no_polygon_axis_padding_m=cfg.step,
                object_buffers=[dict(id=o.get('id'),object_extra_padding_m=o.get('extra_padding',0.),minimum_thickness_padding_m=max(0.,.15-float(np.min(o['size'][:2]))/2) if o.get('polygon') is not None else 0.) for o in objects if o.get('id') in path['blocking_obstacle_ids']]),
            gap_definition='Minimum sampled physical convex-polygon gap; no temporal prediction. SAT axis-wise buffers are not a single Euclidean threshold. Ranking lower bound is approximate.'))
    return rows


def apply_execution_result(result,execution):
    """Match the adapter's blocked-plan color reset after pure selector.update."""
    if execution['path'] is None:
        result['selected_index']=None;result['safe_path_exists']=False
        for path in result['paths']:path['state']='RED' if path['obstacle_blocked'] else 'YELLOW'
        result['status']='NO_SAFE_PATH' if result['paths'] and all(p['obstacle_blocked'] for p in result['paths']) else 'EXECUTION_BLOCKED'
    return result


def replay(snapshot,execution=False,cycles=1,scan_period=.15):
    from vehicle_state_interface_msgs.msg import LidarObstacles
    from nav_msgs.msg import Odometry
    from morai_navigation.scan_obstacle_buffer import ScanObstacleBuffer
    from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
    from morai_navigation.candidate_collision import occupied_polygon
    messages=snapshot['messages'];v=messages['vehicle'];q=v['pose']['orientation'];p=v['pose']['position']
    yaw=math.atan2(2*(q['w']*q['z']+q['x']*q['y']),1-2*(q['y']**2+q['z']**2))
    pose=np.array([p['x'],p['y'],yaw,v['twist']['linear']['x']])
    cfg=InspectionConfig(**{f.name:snapshot.get('parameters',{})[f.name] for f in fields(InspectionConfig) if f.name in snapshot.get('parameters',{})})
    buffer=ScanObstacleBuffer(v['header']['frame_id'])
    for odom in snapshot['odometry_history']:buffer.add_pose(restore(Odometry,odom))
    raw=restore(LidarObstacles,messages['raw']);t=raw.header.stamp.sec+raw.header.stamp.nanosec*1e-9
    # The clock is deliberately the saved scan time: replay never treats an old
    # recording as a current observation. No replay topic/command is published.
    objects=buffer.decode(raw,t,float(snapshot.get('parameters',{}).get('obstacle_timeout',.5)))
    low=snapshot.get('parameters',{}).get('obstacle_min_height_above_base',.1)
    high=snapshot.get('parameters',{}).get('obstacle_max_height_above_base',2.1)
    objects=[o for o in objects if o['center'][2]-o['size'][2]/2<=p['z']+high and o['center'][2]+o['size'][2]/2>=p['z']+low]
    reference=np.array([[x['pose']['position']['x'],x['pose']['position']['y']] for x in messages['route']['poses']])
    result=inspect_candidates(pose,objects,cfg,reference,reference_source='GLOBAL_PATH')
    execution_report=None;selector=None
    if execution:
        from morai_navigation.lattice_road import LatticeRoad
        from morai_navigation.local_route_core import LocalRouteSelector
        from morai_navigation.turn_connector import TurnSettings
        params=snapshot.get('parameters',{})
        rows=json.loads((Path(params['map_path'])/'link_set.json').read_text())
        road=LatticeRoad(rows,messages['route']['link_ids'],params.get('allow_lane_changes',True))
        cfg.cruise_mps=params.get('max_speed_kmh',30.)/3.6
        settings=TurnSettings(**{f.name:params['turn_'+f.name] for f in fields(TurnSettings) if 'turn_'+f.name in params})
        selector=LocalRouteSelector(reference,road,cfg,params.get('maneuver_speed_kmh',10.),settings)
        sequence=[]
        for cycle in range(cycles):
            result=inspect_candidates(pose,objects,cfg,reference,reference_source='GLOBAL_PATH')
            modeled_now=t+cycle*scan_period
            key=(raw.header.stamp.sec,raw.header.stamp.nanosec,cycle) if cycles>1 else (raw.header.stamp.sec,raw.header.stamp.nanosec)
            execution_report=selector.update(result,pose,objects,modeled_now,key)
            sequence.append(dict(cycle=cycle,modeled_elapsed_s=cycle*scan_period,state=execution_report['state'],reason=execution_report['reason']))
            apply_execution_result(result,execution_report)
        execution_report['replay_sequence']=sequence
        execution_report['sequence_scope']='One recorded real observation' if cycles==1 else 'Synthetic distinct scan keys and time progression over the same saved geometry; not additional real sensor observations.'
    return dict(replay_scope='Stateless candidate classification; committed execution path and selector history are captured separately, not reconstructed.',
                snapshot_scope='Independent ROS subscriptions; raw scan may differ from the scan used for displayed markers. Saved replay input itself is immutable.',
                pose=pose,config=cfg.__dict__,objects=objects,result=result,execution=execution_report,
                diagnostics=candidate_diagnostics(result,objects,cfg,pose,selector),
                occupied_polygons=[occupied_polygon(o) for o in objects])

def plot(snapshot,replayed,destination,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    fig,axes=plt.subplots(1,2,figsize=(15,8),layout='constrained')
    pose=np.asarray(replayed['pose']);origin=pose[:2];a=pose[2]
    rotation=np.array([[math.cos(a),math.sin(a)],[-math.sin(a),math.cos(a)]])
    def local(points):return (np.asarray(points)[:,:2]-origin)@rotation.T
    for ax in axes:
        route=snapshot['messages'].get('route',{}).get('poses',[])
        if route:
            points=local([[p['pose']['position']['x'],p['pose']['position']['y']] for p in route])
            ax.plot(*points.T,color='#16864a',lw=1.2,linestyle=':',label='Global path',zorder=1)
        for ob,expanded in zip(replayed['objects'],replayed['occupied_polygons']):
            poly=ob.get('polygon')
            if poly is not None:ax.add_patch(Polygon(local(poly),facecolor='#777777',edgecolor='black',alpha=.7))
            ax.add_patch(Polygon(local(expanded),facecolor='none',edgecolor='#d67600',linewidth=1,linestyle='--'))
            c=local([ob['center']])[0];ax.text(c[0],c[1],str(ob['id']),fontsize=8,clip_on=True)
        cfg=replayed['config'];body=np.array([[-cfg['rear'],-cfg['half_width']],[cfg['front'],-cfg['half_width']],[cfg['front'],cfg['half_width']],[-cfg['rear'],cfg['half_width']]])
        ax.add_patch(Polygon(body,facecolor='#333333',alpha=.7));ax.set_aspect('equal');ax.grid(alpha=.2)
        ax.set_xlabel('Vehicle forward (m)');ax.set_ylabel('Vehicle left (m)');ax.set_xlim(-4,38);ax.set_ylim(-18,14)
    for marker in snapshot['messages'].get('markers',{}).get('markers',[]):
        if marker['ns']=='lattice_candidates' and marker['action']==0:
            points=local([[p['x'],p['y']] for p in marker['points']]);c=marker['color']
            axes[0].plot(points[:,0],points[:,1],color=(c['r'],c['g'],c['b']),lw=1.5)
            axes[0].text(*points[-1],str(marker['id']),fontsize=9,clip_on=True)
    active=snapshot['messages'].get('active',{}).get('poses',[])
    if active:
        points=local([[p['pose']['position']['x'],p['pose']['position']['y']] for p in active]);axes[0].plot(*points.T,color='#00bca8',lw=3,label='Active control path');axes[0].legend()
    for path in replayed['result']['paths']:
        points=local(path['xy']);axes[1].plot(*points.T,color=COLORS[path['state']],lw=1.5)
        axes[1].text(*points[-1],str(path['index']),fontsize=9,clip_on=True)
    d=snapshot['messages'].get('decision',{})
    axes[0].set_title('Captured RViz candidate geometry\n'+d.get('status','')+' / '+d.get('execution_reason',''),fontsize=10)
    r=replayed['result'];ex=replayed.get('execution');scope='fresh selector + full execution check' if ex else 'stateless classification'
    axes[1].set_title('Same immutable saved input: '+scope+'\n'+(ex['reason'] if ex else r['status']),fontsize=10)
    fig.suptitle(title+'\nGray: measured object; orange dash: object buffer. Ego sweep adds its configured margin. Captured selector keeps its committed path; stateless replay re-ranks.',fontsize=11)
    for ax in axes:ax.legend(loc='upper right')
    fig.savefig(destination,dpi=150);plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    cap=sub.add_parser('capture');cap.add_argument('file',type=Path);cap.add_argument('--seconds',type=float,default=8.)
    rep=sub.add_parser('replay');rep.add_argument('file',type=Path);rep.add_argument('--output',type=Path,required=True);rep.add_argument('--title',default='Read-only MORAI lattice audit');rep.add_argument('--baseline-core',type=Path,help='Read an archived lattice_core.py for before/after replay without editing the project.');rep.add_argument('--cycles',type=int,default=1,help='For FSM testing, model distinct scans of the identical saved scene; explicitly synthetic when >1.');rep.add_argument('--scan-period',type=float,default=.15);rep.add_argument('--baseline-selector',type=Path,help='Read archived local_route_core.py for a complete pre-integration selector comparison.');rep.add_argument('--execution',action='store_true',help='Also run a new selector and full road/body validation; committed history is not reconstructed.')
    args=parser.parse_args()
    if args.command=='capture':
        snapshot=capture(args.file,args.seconds);print(json.dumps(dict(file=str(args.file),counts=snapshot['counts'],visual_consistency=snapshot.get('visual_consistency')),indent=2))
    else:
        snapshot=json.loads(args.file.read_text())
        if not 1<=args.cycles<=20 or not 0<args.scan_period<=1.:raise ValueError('Invalid modeled replay sequence')
        if args.baseline_core:
            import importlib.util,sys
            import morai_navigation
            spec=importlib.util.spec_from_file_location('morai_navigation.lattice_core',args.baseline_core)
            module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        if args.baseline_selector:
            import importlib.util,sys
            import morai_navigation
            spec=importlib.util.spec_from_file_location('morai_navigation.local_route_core',args.baseline_selector)
            module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        replayed=replay(snapshot,args.execution,args.cycles,args.scan_period)
        args.output.with_suffix('.json').write_text(json.dumps(plain(replayed),indent=2)+'\n')
        plot(snapshot,replayed,args.output.with_suffix('.png'),args.title)
        print(json.dumps(dict(output=str(args.output),states=[p['state'] for p in replayed['result']['paths']],blockers=[p['blocking_obstacle_ids'] for p in replayed['result']['paths']]),indent=2))

if __name__=='__main__':main()
