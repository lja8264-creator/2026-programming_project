"""Recorded corner: precise swept geometry must preserve all safety buffers.

The saved original candidate is red. The replacement shared collision checker
must classify the same geometry without its former per-axis sampling inflation.
"""
import copy,json,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from morai_common.collision import collision_obstacles
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.turn_connector import TurnSettings

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'verification/current_candidate3_evidence.json'
CAPTURE=ROOT/'verification/current_candidate3_red.json'


@pytest.fixture
def corner():
    if not EVIDENCE.exists() or not CAPTURE.exists():pytest.skip('Recorded candidate3 scene is not present')
    evidence=json.loads(EVIDENCE.read_text());messages=json.loads(CAPTURE.read_text())['messages']
    cfg=InspectionConfig(**evidence['config']);pose=np.array(evidence['pose'])
    objects=copy.deepcopy(evidence['objects'])
    for ob in objects:
        for key in ('center','size','support','polygon','velocity'):
            if key in ob:ob[key]=np.asarray(ob[key],float)
    reference=np.array([[p['pose']['position'][a] for a in ('x','y')] for p in messages['route']['poses']])
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),messages['route']['link_ids'])
    selector=LocalRouteSelector(reference,road,cfg,turn_settings=TurnSettings(enabled=False))
    return SimpleNamespace(evidence=evidence,cfg=cfg,pose=pose,objects=objects,reference=reference,road=road,selector=selector)


def inspect(corner,objects=None):
    return inspect_candidates(corner.pose,corner.objects if objects is None else objects,corner.cfg,
        corner.reference,reference_source='GLOBAL_PATH')


def central(corner):
    path=inspect(corner)['paths'][3]
    return dict(xy=path['xy'],yaw=path['yaw'],global_follow=True)


def test_recorded_old_red_becomes_clear_with_same_buffers_and_geometry(corner):
    old=corner.evidence['result']['paths'][3]
    assert old['obstacle_blocked'] and old['blocking_obstacle_ids']==[3]
    wall=next(o for o in corner.objects if o['id']==3)
    assert wall['extra_padding']==.35 and corner.cfg.margin==.25 and corner.cfg.step==.25
    assert max(0.,.15-float(wall['size'][:2].min())/2)>.14
    result=inspect(corner);path=result['paths'][3]
    assert not path['obstacle_blocked']
    assert np.allclose(path['xy'],old['xy'],atol=1e-7,rtol=0.)
    assert np.allclose(path['yaw'],old['yaw'],atol=1e-7,rtol=0.)
    assert not collision_obstacles(path['xy'],path['yaw'],corner.objects,corner.cfg).any()


def test_unchanged_global_policy_executes_full_validated_central_path(corner):
    result=inspect(corner);chosen=corner.selector.update(result,corner.pose,corner.objects,0.,1)
    assert chosen['state']=='FOLLOW_GLOBAL' and chosen['speed_mps']>0.
    assert chosen['path'] is not None and chosen['path'].get('global_follow')
    assert corner.selector.validate(chosen['path'],corner.pose,corner.objects)==(True,'VALIDATED')
    path=chosen['path'];ds=np.linalg.norm(np.diff(path['xy'],axis=0),axis=1)
    curvature=float(np.abs(np.diff(path['yaw'])/ds).max())
    assert corner.cfg.max_curvature<curvature<corner.cfg.route_curvature_limit
    assert math.degrees(math.atan(curvature*corner.cfg.wheelbase))<corner.cfg.max_steer_deg


@pytest.mark.parametrize('shift_m',[.6,1.0])
def test_near_wall_buffers_and_actual_intrusion_still_block(corner,shift_m):
    objects=copy.deepcopy(corner.objects);wall=next(o for o in objects if o['id']==3)
    # At 0.6m shift the saved 0.89m physical gap is still positive, so
    # retained safety buffers must stop it before physical overlap occurs.
    if shift_m<.89:
        old_gap=corner.evidence['diagnostics'][3]['sampled_physical_gap_m']
        assert old_gap-shift_m>0.
    shift=shift_m*np.array([-math.sin(wall['yaw']),math.cos(wall['yaw'])])
    wall['center'][:2]+=shift;wall['polygon']+=shift
    result=inspect(corner,objects)
    assert result['paths'][3]['obstacle_blocked'] and 3 in result['paths'][3]['blocking_obstacle_ids']
    assert corner.selector.validate(central(corner),corner.pose,objects)==(False,'FULL_BODY_COLLISION')
    assert wall['extra_padding']==.35 and corner.cfg.margin==.25


def test_new_occupied_body_area_blocks_previously_safe_central_path(corner):
    path=central(corner);point=path['xy'][40]
    footprint=point+np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
    intrusion=dict(id=100001,center=np.r_[point,1.],size=np.array([1.,1.,2.]),yaw=0.,
        polygon=footprint,velocity=np.zeros(2),extra_padding=.2)
    objects=corner.objects+[intrusion];result=inspect(corner,objects)
    assert result['paths'][3]['obstacle_blocked'] and intrusion['id'] in result['paths'][3]['blocking_obstacle_ids']
    assert corner.selector.validate(path,corner.pose,objects)==(False,'FULL_BODY_COLLISION')


def test_recorded_occupancy_wire_preserves_clearance_and_blocks_new_wall_intrusion(corner):
    from builtin_interfaces.msg import Time
    from morai_common.occupancy import decode_occupancy
    from morai_common.safety import VehicleEnvelope,braking_envelope
    from morai_navigation.planning_occupancy import occupancy_message
    stamp=Time(sec=100);now=100.;path=central(corner)
    envelope=VehicleEnvelope(front=corner.cfg.front,rear=corner.cfg.rear,
        half_width=corner.cfg.half_width,margin=corner.cfg.margin,continuous_polygon_sweep=True)
    def wire(objects):
        message=occupancy_message(objects,stamp,'mgeo_local',1,now)
        return decode_occupancy(message,now,'mgeo_local',1)[0]
    decoded=wire(corner.objects)
    wall=next(o for o in decoded if o['source_id']==3)
    # Measurement and thin-wall padding is baked into the wire polygon once.
    assert wall['extra_padding']==0. and float(wall['size'][:2].min())>=.3
    assert corner.selector.validate(path,corner.pose,decoded)==(True,'VALIDATED')
    assert not collision_obstacles(path['xy'],path['yaw'],decoded,envelope).any()
    guard=braking_envelope(corner.pose,decoded,envelope,requested_speed=4.88)
    assert guard['reason']=='CLEAR' and not guard['emergency']
    moved=copy.deepcopy(corner.objects);raw_wall=next(o for o in moved if o['id']==3)
    shift=.6*np.array([-math.sin(raw_wall['yaw']),math.cos(raw_wall['yaw'])])
    raw_wall['center'][:2]+=shift;raw_wall['polygon']+=shift
    decoded_intrusion=wire(moved)
    assert corner.selector.validate(path,corner.pose,decoded_intrusion)==(False,'FULL_BODY_COLLISION')
    assert collision_obstacles(path['xy'],path['yaw'],decoded_intrusion,envelope).any()


def write_artifacts():
    """Write the same-geometry classification comparison and buffer proof."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from matplotlib.lines import Line2D
    from morai_common.collision import _sampled_collision_mask
    from morai_common.continuous_collision import _hull,_distance2
    scene=corner.__wrapped__();result=inspect(scene)
    chosen=scene.selector.update(result,scene.pose,scene.objects,0.,1)
    path=chosen['path'];wall=next(o for o in scene.objects if o['id']==3)
    xy=path['xy'];yaw=path['yaw'];cfg=scene.cfg
    forward=np.column_stack([np.cos(yaw),np.sin(yaw)]);left=np.column_stack([-forward[:,1],forward[:,0]])
    def rectangles(padding):
        return (xy[:,None,:]+forward[:,None,:]*np.array([cfg.front+padding,cfg.front+padding,-cfg.rear-padding,-cfg.rear-padding])[None,:,None]
            +left[:,None,:]*np.array([cfg.half_width+padding,-cfg.half_width-padding,-cfg.half_width-padding,cfg.half_width+padding])[None,:,None])
    physical=rectangles(0.);padded=rectangles(cfg.margin);old_padded=rectangles(cfg.margin+cfg.step)
    following=np.r_[np.arange(1,len(xy)),len(xy)-1]
    delta=np.abs((yaw[following]-yaw+math.pi)%(2*math.pi)-math.pi)
    radius=math.hypot(max(cfg.front+cfg.margin,cfg.rear+cfg.margin),cfg.half_width+cfg.margin)
    bound=radius*(1.-np.cos(delta/2.))+.5*np.linalg.norm(xy[following]-xy,axis=1)*np.tan(delta/4.)
    object_padding=wall['extra_padding']+max(0.,.15-float(wall['size'][:2].min())/2)
    hulls=[_hull(np.r_[padded[i],padded[following[i]]]) for i in range(len(xy))]
    distances=np.array([math.sqrt(_distance2(hull,wall['polygon'])) for hull in hulls])
    net=distances-object_padding-bound;i=int(np.argmin(net))
    old_mask=_sampled_collision_mask(xy,yaw,scene.objects,cfg)
    validation=scene.selector.validate(path,scene.pose,scene.objects)
    assert old_mask.any() and not collision_obstacles(xy,yaw,scene.objects,cfg).any()
    assert validation==(True,'VALIDATED') and chosen['state']=='FOLLOW_GLOBAL'
    report=dict(read_only_offline=True,production_modified=False,source_capture=str(CAPTURE),source_evidence=str(EVIDENCE),
        same_geometry=True,xy_max_difference_m=float(np.max(np.abs(xy-np.array(scene.evidence['result']['paths'][3]['xy'])))),
        before=dict(candidate3='RED',blocker_ids=[3],execution='NO_EXECUTABLE_PATH: STEERING_LIMIT',sampled_full_body_collision=bool(old_mask.any())),
        after=dict(candidate3=result['paths'][3]['state'],selected_index=result['selected_index'],execution_state=chosen['state'],
            execution_reason=chosen['reason'],full_validation=validation,target_speed_mps=chosen['speed_mps']),
        retained_policy=dict(vehicle_margin_m=cfg.margin,object_extra_padding_m=wall['extra_padding'],
            minimum_thickness_padding_m=object_padding-wall['extra_padding'],sampling_step_m=cfg.step,
            max_steering_deg=cfg.max_steer_deg,physical_global_curvature_limit=cfg.route_curvature_limit),
        clearance=dict(recorded_sampled_physical_gap_m=scene.evidence['diagnostics'][3]['sampled_physical_gap_m'],
            minimum_continuous_net_clearance_m=float(net.min()),closest_segment_index=i,
            rotation_and_axle_arc_bound_m=float(bound[i])),
        note='Static polygon intervals use the hull of both endpoint margin-padded bodies, plus conservative body-rotation and axle-arc bounds. Dynamic prediction and all policy padding remain enabled.')
    target=ROOT/'verification';(target/'corner3_before_after.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(11,6.2),sharex=True,sharey=True)
    angles=np.linspace(0.,2*math.pi,64,endpoint=False)
    offsets=object_padding/math.cos(math.pi/64)*np.column_stack([np.cos(angles),np.sin(angles)])
    buffered=_hull((wall['polygon'][:,None,:]+offsets[None,:,:]).reshape(-1,2))
    for ax,title,color,body in zip(axes,
            ['Before: candidate 3 RED','After: candidate 3 YELLOW / FOLLOW_GLOBAL'],
            ['#cf3835','#b98a00'],[old_padded[i],hulls[i]]):
        for ob in scene.objects:
            ax.add_patch(Polygon(ob['polygon'],closed=True,color='#bfc4ca',alpha=.55,lw=.6))
        ax.add_patch(Polygon(buffered,closed=True,facecolor='#d58280',edgecolor='#bc6561',alpha=.35,lw=1.))
        ax.add_patch(Polygon(wall['polygon'],closed=True,facecolor='#ad2925',edgecolor='#ad2925',lw=1.5))
        ax.plot(xy[:,0],xy[:,1],color=color,lw=2.6)
        ax.add_patch(Polygon(body,closed=True,facecolor=color,edgecolor=color,alpha=.23,lw=1.5))
        ax.add_patch(Polygon(physical[i],closed=True,facecolor='none',edgecolor='#20262e',lw=1.4))
        ax.scatter(*xy[i],c='#20262e',s=18)
        ax.set_aspect('equal',adjustable='box');ax.set_xlim(173.5,186);ax.set_ylim(1474,1487)
        ax.grid(alpha=.2);ax.set_xlabel('Map X (m)');ax.set_title(title,fontsize=11,pad=10)
    axes[0].set_ylabel('Map Y (m)')
    axes[0].text(.035,.035,'Old: +0.25 m on each sampled body axis',transform=axes[0].transAxes,fontsize=8)
    axes[1].text(.035,.035,f'Continuous net clearance: {net.min():.3f} m',transform=axes[1].transAxes,fontsize=8)
    fig.suptitle('Same corner path and safety buffers; sampling covered by continuous geometry',fontsize=13,y=.98)
    fig.legend(handles=[Line2D([],[],color='#cf3835',lw=2.5,label='Original path classification'),
        Line2D([],[],color='#b98a00',lw=2.5,label='New path classification'),
        Polygon([[0,0],[1,0],[1,1]],facecolor='none',edgecolor='#20262e',label='Physical vehicle body'),
        Polygon([[0,0],[1,0],[1,1]],facecolor='#d58280',alpha=.4,label='Retained wall buffers')],
        loc='upper center',bbox_to_anchor=(.5,.935),ncol=4,fontsize=8,frameon=False)
    fig.text(.5,.045,'Unchanged: 0.25 m vehicle margin + 0.35 m object padding + 0.141 m thin-wall padding.',
        ha='center',fontsize=9)
    fig.text(.5,.018,'Full body, motion, mapped road, entry and physical steering checks pass; inward wall / new intrusion still block.',
        ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.13,1,.89));fig.savefig(target/'corner3_before_after.png',dpi=170);plt.close(fig)
    return report


if __name__=='__main__':print(json.dumps(write_artifacts(),indent=2))
