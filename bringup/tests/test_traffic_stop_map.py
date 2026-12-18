import numpy as np
from morai_navigation.traffic_stop_map import TrafficStopMap
from morai_navigation.traffic_signal_projection import CameraCalibration,associate_signal


def map_scene():
    nodes=[dict(idx='stop',point=[60.,0.,0.],on_stop_line=True),dict(idx='end',point=[120.,0.,0.],on_stop_line=False)]
    links=[dict(idx='cross',from_node_idx='stop',to_node_idx='end',points=[[60.,0.,0.],[120.,0.,0.]],related_signal='straight')]
    signals=[dict(idx='ours',type='car',point=[70.,0.,4.],link_id_list=['cross']),
        dict(idx='side',type='car',point=[70.,-10.,4.],link_id_list=[])]
    return TrafficStopMap(links,nodes,signals)


def test_only_route_controlled_stop_is_selected():
    m=map_scene();ref=np.c_[np.arange(0.,121.,.25),np.zeros(484)]
    targets=m.route_targets(ref,['cross'])
    assert len(targets)==1 and targets[0].station_m==60. and targets[0].signal_ids==('ours',)
    assert not m.route_targets(ref,[])
    assert not m.route_targets(ref[::-1],['cross'])


def detection_at(uv,name='red'):
    names=['red','yellow','green','left_only','left_and_green','red_yellow']
    return dict(class_id=names.index(name),name=name,confidence=.95,xyxy=[uv[0]-8,uv[1]-4,uv[0]+8,uv[1]+4])


def test_projected_route_head_ignores_side_red_and_matches_own_green():
    m=map_scene();c=CameraCalibration();p=np.zeros(3);q=[0,0,0,1]
    uv={k:c.project(s['point'],p,q)for k,s in m.signals.items()}
    side=detection_at(uv['side']);green=detection_at(uv['ours'],'green')
    assert associate_signal([side],['ours'],m.signals,c,p,q,'straight')[0]=='UNKNOWN'
    assert associate_signal([side,green],['ours'],m.signals,c,p,q,'straight')[0]=='GO'
    assert associate_signal([detection_at(uv['ours'])],['ours'],m.signals,c,p,q,'straight')[0]=='STOP'


def test_red_yellow_stops_and_arrow_permission_follows_maneuver():
    m=map_scene();c=CameraCalibration();p=np.zeros(3);q=[0,0,0,1];uv=c.project(m.signals['ours']['point'],p,q)
    for name in ['red','red_yellow','yellow']:
        assert associate_signal([detection_at(uv,name)],['ours'],m.signals,c,p,q,'straight')[0]=='STOP'
    d=[detection_at(uv,'left_only')]
    assert associate_signal(d,['ours'],m.signals,c,p,q,'straight')[0]=='STOP'
    assert associate_signal(d,['ours'],m.signals,c,p,q,'left')[0]=='GO'


def test_projection_is_ambiguous_if_two_mapped_heads_overlap():
    m=map_scene();m.signals['side']['point']=m.signals['ours']['point']
    c=CameraCalibration();p=np.zeros(3);q=[0,0,0,1];uv=c.project(m.signals['ours']['point'],p,q)
    assert associate_signal([detection_at(uv,'green')],['ours'],m.signals,c,p,q,'straight')[0]=='UNKNOWN'


def test_calibration_forward_axis_and_horizontal_fov():
    c=CameraCalibration(xyz_m=(0,0,0));p=np.zeros(3);q=[0,0,0,1]
    np.testing.assert_allclose(c.project([10,0,0],p,q),[320.,240.])
    np.testing.assert_allclose(c.project([10,5,0],p,q),[160.,240.])
    assert c.project([-10,0,0],p,q) is None


def test_bounded_map_altitude_uncertainty_cannot_hide_arbitrary_or_ambiguous_heads():
    c=CameraCalibration(xyz_m=(0,0,0));p=np.zeros(3);q=[0,0,0,1]
    lights={'ours':dict(point=[20.,0.,4.])}
    shifted=detection_at(c.project([20.,0.,5.],p,q),'green')
    assert associate_signal([shifted],['ours'],lights,c,p,q,'straight')[0]=='UNKNOWN'
    assert associate_signal([shifted],['ours'],lights,c,p,q,'straight',height_uncertainty_m=1.5)[0]=='GO'
    far=detection_at(c.project([20.,0.,7.5],p,q),'green')
    assert associate_signal([far],['ours'],lights,c,p,q,'straight',height_uncertainty_m=1.5)[0]=='UNKNOWN'
    lights['other']=dict(point=[20.,0.,5.])
    assert associate_signal([shifted],['ours'],lights,c,p,q,'straight',height_uncertainty_m=1.5)[0]=='UNKNOWN'


def test_revisited_stop_associates_maneuver_per_passage():
    m=map_scene()
    m.links['left']=dict(idx='left',from_node_idx='stop',to_node_idx='end',
        points=[[60.,0.,0.],[65.,0.,0.],[70.,5.,0.],[70.,15.,0.]],related_signal='left')
    m.controlled['left']=['ours']
    corners=np.array([[0.,0.],[60.,0.],[65.,0.],[70.,5.],[70.,15.],
                      [70.,25.],[40.,25.],[40.,0.],[60.,0.],[120.,0.]])
    ref=np.vstack([a+np.linspace(0.,1.,max(2,int(np.linalg.norm(b-a)/.25)),endpoint=False)[:,None]*(b-a)
                   for a,b in zip(corners[:-1],corners[1:])] + [corners[-1:]])
    targets=m.route_targets(ref,['left','cross'])
    assert [target.maneuver for target in targets]==['left','straight']
    assert targets[1].station_m>targets[0].station_m+50


def test_unmatched_downstream_route_does_not_remove_stop_obligation():
    import pytest
    m=map_scene()
    ref=np.vstack([np.c_[np.arange(0.,61.),np.zeros(61)],
                   np.c_[np.full(20,60.),np.arange(1.,21.)]])
    with pytest.raises(ValueError,match='Ambiguous'):
        m.route_targets(ref,['cross'])


def test_destination_at_stop_line_keeps_a_valid_approach_and_unknown_permission():
    from types import SimpleNamespace
    from morai_navigation.traffic_light_fsm import TrafficLightFSM
    from morai_navigation.traffic_light_fsm_node import TrafficLightFsmNode
    m=map_scene();ref=np.c_[np.arange(0.,61.01,.25),np.zeros(245)]
    targets=m.route_targets(ref,['cross'])
    assert len(targets)==1 and targets[0].station_m==60.
    assert targets[0].maneuver=='unknown'
    node=SimpleNamespace(fsm=TrafficLightFSM(),signal_source='simulator_udp')
    node.fsm.set_target(targets[0].key)
    node.fsm.observe('GO',10.,10.);node.fsm.observe('GO',10.2,10.2)
    TrafficLightFsmNode.observe_target(node,targets[0],10.3)
    assert node.fsm.color=='UNKNOWN' and not node.fsm.green_ready
    assert node.fsm.update(60.,0.,10.3,50/3.6)['speed_limit_mps']>0.
    assert node.fsm.update(4.5,0.,10.3,50/3.6)['stop']


def test_plain_green_and_left_arrow_have_distinct_permission_diagnostics():
    m=map_scene();c=CameraCalibration();p=np.zeros(3);q=[0,0,0,1]
    uv=c.project(m.signals['ours']['point'],p,q)
    color,audit=associate_signal([detection_at(uv,'green')],['ours'],m.signals,c,p,q,'left')
    assert color=='STOP' and audit['observed_classes']==['green']
    assert audit['permission_reason']=='WAIT_LEFT_ARROW'
    color,audit=associate_signal([detection_at(uv,'left_and_green')],['ours'],m.signals,c,p,q,'left')
    assert color=='GO' and audit['permission_reason']=='LEFT_ARROW_CONFIRMED'


def test_signal_association_thresholds_scale_with_image_resolution():
    from dataclasses import replace
    m=map_scene();p=np.zeros(3);q=[0,0,0,1]
    for scale in (1,2,3):
        c=CameraCalibration(width=640*scale,height=360*scale)
        uv=c.project(m.signals['ours']['point'],p,q)
        for offset,expected in ((20.,'GO'),(40.,'UNKNOWN')):
            # Offset away from the neighboring signal, same angular box/error.
            center=uv-np.array([offset*scale,0.])
            d=detection_at(center,'green')
            d['xyxy']=[center[0]-40*scale,center[1]-8*scale,center[0]+40*scale,center[1]+8*scale]
            assert associate_signal([d],['ours'],m.signals,c,p,q,'straight')[0]==expected
        ambiguous=dict(m.signals,duplicate=dict(m.signals['ours']))
        d=detection_at(uv,'green')
        assert associate_signal([d],['ours'],ambiguous,c,p,q,'straight')[0]=='UNKNOWN'
