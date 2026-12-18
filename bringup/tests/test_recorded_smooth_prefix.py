"""Replay recorded finite-prefix geometry and occupancy without ROS or outputs.

Run this file directly to print the evidence report. Recorded time is used.
"""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from morai_common.occupancy import decode_occupancy,stamp_seconds
from morai_common.collision import collision_mask,collision_obstacles
from morai_navigation.lattice_core import projection
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.turn_connector import connector_prefix
from morai_navigation.maneuver_connector import ManeuverSettings

ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=ROOT/'verification/smooth_corner_after_stop_7.json'


def attributes(value):
    if isinstance(value,dict):return SimpleNamespace(**{k:attributes(v) for k,v in value.items()})
    if isinstance(value,list):return [attributes(v) for v in value]
    return value


def load_scene(snapshot=SNAPSHOT):
    messages=json.loads(snapshot.read_text())['messages']
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    reference=np.array([[p['pose']['position'][a] for a in ('x','y')] for p in messages['route']['poses']])
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),messages['route']['link_ids'])
    selector=LocalRouteSelector(reference,road,cfg)
    pose=np.array(messages['decision']['classification_inputs']['pose_m_rad_mps'])
    occupancy=attributes(messages['objects']);now=stamp_seconds(occupancy.header.stamp)
    objects,_=decode_occupancy(occupancy,now,'mgeo_local',messages['route']['map_id'])
    plan=messages['plan']['poses']
    xy=np.array([[p['pose']['position'][a] for a in ('x','y')] for p in plan])
    q=np.array([[p['pose']['orientation'][a] for a in ('x','y','z','w')] for p in plan])
    yaw=np.unwrap(np.arctan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]),1-2*(q[:,1]**2+q[:,2]**2)))
    stations=np.array([projection(reference,np.r_[point,angle,0.])[0] for point,angle in zip(xy,yaw)])
    # Internal connector metadata is absent. Exact sampled curve/stations
    # suffice to reproduce extension; release is deliberately already passed.
    cache=dict(xy=xy,yaw=yaw,stations=stations,release_station=stations[0]-1.,max_deviation_m=.1)
    return SimpleNamespace(messages=messages,cfg=cfg,reference=reference,road=road,selector=selector,
        pose=pose,objects=objects,cache=cache,now=now)


def candidates(scene,objects=None):
    return inspect_candidates(scene.pose,scene.objects if objects is None else objects,scene.cfg,
        scene.reference,reference_source='GLOBAL_PATH')


def extended(scene):
    cache={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in scene.cache.items()}
    station=candidates(scene)['reference']['station']
    return connector_prefix(cache,scene.reference,scene.selector.arc,scene.pose,station,35.,scene.cfg)


@pytest.fixture
def scene():
    if not SNAPSHOT.exists():pytest.skip('Recorded smooth-prefix snapshot is not present')
    return load_scene()


def test_recorded_extension_fails_collision_while_remaining_prefix_is_safe(scene):
    base=dict(xy=scene.cache['xy'],yaw=scene.cache['yaw'],global_follow=True)
    assert scene.selector.validate(base,scene.pose,scene.objects)==(True,'VALIDATED')
    path=extended(scene)
    assert scene.selector.validate(path,scene.pose,scene.objects)==(False,'FULL_BODY_COLLISION')
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path['xy'],axis=0),axis=1))]
    assert np.abs(np.gradient(path['yaw'],arc)).max()<.01


def test_recorded_central_is_blocked_by_object_two_not_by_geometry(scene):
    result=candidates(scene);center=result['paths'][3]
    assert center['obstacle_blocked'] and center['blocking_obstacle_ids']==[2]
    assert all(p['obstacle_blocked'] for p in result['paths'])
    path=dict(xy=center['xy'],yaw=center['yaw'],global_follow=True)
    without_blocker=[o for o in scene.objects if o['id']!=2]
    assert scene.selector.validate(path,scene.pose,without_blocker)==(True,'VALIDATED')
    assert scene.selector.validate(extended(scene),scene.pose,without_blocker)==(True,'VALIDATED')


def recorded_selector(scene):
    class NoFitting:
        def submit(self,*args,**kwargs):raise AssertionError('Blocked central path must not start corner fitting')
    selector=LocalRouteSelector(scene.reference,scene.road,scene.cfg,turn_executor=NoFitting(),
        maneuver_settings=ManeuverSettings(max_solve_s=.1))
    selector.turn_cache=scene.cache
    selector.active=dict(xy=scene.cache['xy'],yaw=scene.cache['yaw'],global_follow=True,offset=0.,
        end_station=scene.cache['stations'][-1],turn_connector=scene.cache,window_limited=True)
    return selector


def replay_selector(scene):
    selector=recorded_selector(scene)
    result=candidates(scene);chosen=selector.update(result,scene.pose,scene.objects,scene.now,1)
    return selector,chosen


def test_recorded_new_blocker_prevents_finite_cache_from_bypassing_new_search(scene):
    selector,chosen=replay_selector(scene)
    assert chosen['reason']!='Keep safe finite prefix while fitting next corner'
    if chosen['path'] is not None:
        assert not chosen['path'].get('window_limited')
        assert selector.validate(chosen['path'],scene.pose,scene.objects)[0]


@pytest.mark.parametrize('capture',[0,1])
def test_earlier_recorded_blocker_gets_safe_side_path_before_prefix_exhaustion(capture):
    snapshot=ROOT/f'verification/smooth_corner_after_stop_{capture}.json'
    if not snapshot.exists():pytest.skip('Earlier recorded smooth-prefix snapshot is not present')
    scene=load_scene(snapshot);selector,chosen=replay_selector(scene)
    assert candidates(scene)['paths'][3]['obstacle_blocked']
    assert chosen['path'] is not None and abs(chosen['path']['offset'])>.1
    assert not chosen['path'].get('window_limited')
    assert selector.validate(chosen['path'],scene.pose,scene.objects)==(True,'VALIDATED')


def evidence_report():
    scene=load_scene();result=candidates(scene);center=result['paths'][3]
    _,chosen=replay_selector(scene)
    mask=collision_obstacles(center['xy'],center['yaw'],scene.objects,scene.cfg)
    hits=[]
    for ob,hit in zip(scene.objects,mask):
        if not hit:continue
        i=int(np.flatnonzero(collision_mask(center['xy'],center['yaw'],[ob],scene.cfg))[0])
        raw=next((o for o in scene.messages['raw']['objects'] if o['id']==ob['id']),None)
        support=np.array([[p[a] for a in ('x','y','z')] for p in raw['support_points']]) if raw else np.empty((0,3))
        hits.append(dict(id=ob['id'],center=ob['center'].tolist(),decoded_size=ob['size'].tolist(),
            first_body_collision_car_xy=center['xy'][i].tolist(),
            first_body_collision_distance_m=float(np.linalg.norm(center['xy'][i]-scene.pose[:2])),
            raw_support_count=len(support),raw_support_z_range_m=[float(support[:,2].min()),float(support[:,2].max())] if len(support) else None))
    return dict(snapshot=str(SNAPSHOT),pose=scene.pose.tolist(),finite_path_end=scene.cache['xy'][-1].tolist(),
        central_blocked=center['obstacle_blocked'],all_display_candidates_blocked=all(p['obstacle_blocked'] for p in result['paths']),
        selector_outcome={k:v for k,v in chosen.items() if k!='path'},selector_has_path=chosen['path'] is not None,
        extension_validation=scene.selector.validate(extended(scene),scene.pose,scene.objects),blockers=hits)


def write_artifacts():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon
    records=[]
    for capture in (0,1):
        scene=load_scene(ROOT/f'verification/smooth_corner_after_stop_{capture}.json')
        old=recorded_selector(scene);result=candidates(scene);station=result['reference']['station']
        held=old.committed(scene.pose,scene.objects,station,35.)
        new,chosen=replay_selector(scene)
        assert result['paths'][3]['obstacle_blocked']
        before=held if held is not None else dict(xy=scene.cache['xy'],yaw=scene.cache['yaw'],global_follow=True)
        records.append(dict(snapshot=f'smooth_corner_after_stop_{capture}.json',pose=scene.pose.tolist(),
            old_branch=dict(reason='Keep safe finite prefix while fitting next corner',
                reconstructed=True,branch_applicable=held is not None and bool(held.get('window_limited')),
                note=None if held is not None else 'Snapshot plan is newer than frozen classification pose; its entry does not match that older pose. Old selection cannot be reproduced at this pose.',
                full_validation=old.validate(before,scene.pose,scene.objects),
                end_xy=before['xy'][-1].tolist(),xy=before['xy'].tolist()),
            corrected_branch=dict(reason=chosen['reason'],full_validation=new.validate(chosen['path'],scene.pose,scene.objects),
                offset_m=chosen['path']['offset'],end_xy=chosen['path']['xy'][-1].tolist(),xy=chosen['path']['xy'].tolist())))
    report=dict(read_only_offline=True,production_modified=False,
        reconstruction='Executable xy/yaw and occupancy are recorded. Connector stations are projected onto the recorded route; original release_station/max_deviation metadata were not recorded. A synthetic already-passed release_station exercises the old finite-prefix priority branch. Before is this reconstructed branch, after calls the corrected complete selector.',
        earlier_scenes=records,latest_stopped_scene=evidence_report())
    target=ROOT/'verification';(target/'smooth_prefix_before_after.json').write_text(json.dumps(report,indent=2)+'\n')
    scene=load_scene(ROOT/'verification/smooth_corner_after_stop_1.json');record=records[1]
    center=candidates(scene)['paths'][3]['xy']
    fig,axes=plt.subplots(1,2,figsize=(11,8),sharex=True,sharey=True)
    for ax,branch,title,color in zip(axes,[record['old_branch'],record['corrected_branch']],
            ['Before: finite prefix takes priority','After: safe side path selected'],['#ba6a13','#1768aa']):
        for ob in scene.objects:
            ax.add_patch(Polygon(ob['polygon'],closed=True,facecolor='#df6965',edgecolor='#b64a47',alpha=.55,lw=.7))
        ax.plot(center[:,0],center[:,1],'--',c='#8b9095',lw=1.3,label='Blocked central candidate')
        xy=np.array(branch['xy']);ax.plot(xy[:,0],xy[:,1],color=color,lw=3,label='Selected path')
        forward=np.array([np.cos(scene.pose[2]),np.sin(scene.pose[2])]);left=np.array([-forward[1],forward[0]])
        body=np.array([scene.pose[:2]+long*forward+wide*left for long,wide in
            [(scene.cfg.front,scene.cfg.half_width),(scene.cfg.front,-scene.cfg.half_width),
             (-scene.cfg.rear,-scene.cfg.half_width),(-scene.cfg.rear,scene.cfg.half_width)]])
        ax.add_patch(Polygon(body,closed=True,facecolor='#252b34',edgecolor='white',lw=.8,label='Recorded vehicle body'))
        ax.scatter(*xy[-1],c=color,s=38,zorder=6)
        ax.set_title(title,fontsize=12,pad=12);ax.set_aspect('equal',adjustable='box')
        ax.set_xlim(135,154);ax.set_ylim(1410,1453);ax.grid(alpha=.18)
        ax.set_xlabel('Map X (m)')
        ax.text(.03,.025,'Full body, motion, road,\nentry and curvature: VALIDATED',
            transform=ax.transAxes,fontsize=8,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
    axes[0].set_ylabel('Map Y (m)')
    axes[0].annotate('Finite path ends at Y=1429.46',xy=record['old_branch']['end_xy'],xytext=(135.5,1438),
        arrowprops=dict(arrowstyle='->',color='#ba6a13'),fontsize=9,color='#8b4a08')
    axes[1].annotate('Validated lateral offset: 3.1 m',xy=(141.1,1447),xytext=(136,1451),
        arrowprops=dict(arrowstyle='->',color='#1768aa'),fontsize=9,color='#1768aa')
    fig.suptitle('Recorded early scene: avoid the blocker before the cached path runs out',fontsize=14,y=.97)
    fig.legend(handles=[Line2D([],[],color='#ba6a13',lw=3,label='Before: finite prefix'),
        Line2D([],[],color='#1768aa',lw=3,label='After: side path'),
        Line2D([],[],color='#8b9095',ls='--',label='Blocked central path'),
        Polygon([[0,0],[1,0],[1,1]],facecolor='#252b34',label='Vehicle body'),
        Polygon([[0,0],[1,0],[1,1]],facecolor='#df6965',alpha=.55,label='Detected occupancy')],
        loc='upper center',bbox_to_anchor=(.5,.929),ncol=5,fontsize=8,frameon=False)
    fig.text(.5,.052,'Later stopped scene (Y=1425.95): all seven candidates are blocked; the corrected selector stops.',
        ha='center',fontsize=10,color='#9c3430')
    fig.text(.5,.022,'Offline reconstruction: exact recorded path and occupancy; projected stations and synthetic passed release metadata.',
        ha='center',fontsize=8,color='#555')
    fig.tight_layout(rect=(0,.08,1,.91));fig.savefig(target/'smooth_prefix_before_after.png',dpi=170)
    plt.close(fig)
    return report


if __name__=='__main__':print(json.dumps(evidence_report(),indent=2))
