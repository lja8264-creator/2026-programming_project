import numpy as np
from morai_navigation.lattice_core import plan,LatticeConfig,collides
from morai_navigation.lattice_road import LatticeRoad


def rows(adjacent=True):
    a={'idx':'a','points':[[-10.,0.,0.],[100.,0.,0.]],'width_start':3.5,'width_end':3.5,
       'can_move_left_lane':adjacent,'left_lane_change_dst_link_idx':'b'}
    b={'idx':'b','points':[[-10.,3.5,0.],[100.,3.5,0.]],'width_start':3.5,'width_end':3.5}
    return [a,b]


def reference():return np.column_stack([np.arange(0.,81.,.5),np.zeros(162)])


def obstacle(x=20.,y=0.,width=1.8):return {'center':np.array([x,y]),'size':np.array([4.,width]),'yaw':0.}


def test_clear_road_prefers_global_reference():
    r=plan(reference(),[5.,0.,0.,0.],[],LatticeRoad(rows(),['a']))
    assert not r['blocked'] and r['selected']['offset']==0.
    assert type(r['terminal']) is bool
    assert np.max(np.abs(r['selected']['xy'][:,1]))<1e-8


def test_static_obstacle_uses_only_permitted_adjacent_lane():
    r=plan(reference(),[5.,0.,0.,0.],[obstacle()],LatticeRoad(rows(),['a']))
    assert not r['blocked'],[(p['offset'],p['reason']) for p in r['paths']]
    assert r['selected']['offset']==3.5
    assert not collides(r['selected']['xy'],r['selected']['yaw'],[obstacle()],LatticeConfig())
    assert r['selected']['xy'][0].tolist()==[5.,0.]
    assert any(p['reason']=='collision' and p['offset']==0. for p in r['paths'])


def test_no_authorized_space_or_wall_blocks_all_candidates():
    assert plan(reference(),[5.,0.,0.,0.],[obstacle()],LatticeRoad(rows(False),['a']))['blocked']
    assert plan(reference(),[5.,0.,0.,0.],[obstacle(width=20.)],LatticeRoad(rows(),['a']))['blocked']
    data=rows();data[1]['opp_traffic']=True
    assert plan(reference(),[5.,0.,0.,0.],[obstacle()],LatticeRoad(data,['a']))['blocked']


def test_rotated_wall_collision_and_vehicle_front_not_center_only():
    obs={'center':np.array([3.,0.]),'size':np.array([.05,8.]),'yaw':.3}
    assert collides(np.array([[0.,0.]]),np.array([0.]),[obs],LatticeConfig())
    assert not collides(np.array([[0.,8.]]),np.array([0.]),[obs],LatticeConfig())


def test_curved_reference_and_goal_finish():
    theta=np.linspace(-.4,2.,250);road=np.column_stack([35*np.sin(theta),35*(1-np.cos(theta)),np.zeros(len(theta))])
    ref=road[50:200,:2];pose=[*ref[10],theta[60],0.]
    lane=[{'idx':'curve','points':road.tolist(),'width_start':3.5,'width_end':3.5}]
    r=plan(ref,pose,[],LatticeRoad(lane,['curve']))
    assert not r['blocked'],[(p['offset'],p['reason']) for p in r['paths']]
    end=[*reference()[-1],0.,0.]
    assert plan(reference(),end,[],LatticeRoad(rows(),['a']))['finished']


def test_low_speed_closed_loop_avoids_and_rejoins_without_receding_target():
    import math
    from morai_navigation.follower_core import Follower
    data=rows()
    road=LatticeRoad(data,['a']);ref=np.column_stack([np.arange(0,81,.5),np.zeros(162)]);obs=[{'center':np.array([20.,0.]),'size':np.array([4.,1.8]),'yaw':0.}]
    pose=np.array([5.,0.,0.,.6]);progress=None;offset=0.;committed=None;follower=None;cfg=LatticeConfig();max_y=0.
    for step in range(900):
     if step%3==0:
      result=plan(ref,pose,obs,road,cfg,progress,offset,committed)
      assert not result['blocked'],('blocked',step,pose,[(p['offset'],p['reason']) for p in result['paths']])
      if result['finished']:break
      p=result['selected'];committed=p;progress=result['station'];offset=p['offset'];steer=follower.steer if follower else 0.
      follower=Follower(np.column_stack([p['xy'],np.zeros(len(p['xy'])),np.ones(len(p['xy']))]),3.,sign=1);follower.steer=steer
     speed,steer,stop=follower.command(pose,1,.1)
     assert not stop,(step,pose,follower.reason)
     v=min(speed/3.6,.6);tire=steer*math.radians(36.25)
     pose[0]+=v*math.cos(pose[2])*.1;pose[1]+=v*math.sin(pose[2])*.1;pose[2]+=v/2.7*math.tan(tire)*.1;pose[3]=v
     assert not collides(pose[None,:2],pose[None,2],obs,cfg),(step,pose)
     max_y=max(max_y,pose[1])
     if pose[0]>36 and abs(pose[1])<.3:break
    
    assert pose[0]>30 and max_y>2.5

def test_lane_edge_pose_can_recenter_without_ignoring_real_body_boundary():
    import math
    from morai_navigation.lattice_core import vehicle_samples
    cfg=LatticeConfig();road=LatticeRoad(rows(False),['a']);pose=np.array([5.,-.49,math.radians(4.),0.])
    assert road.contains(vehicle_samples(pose[None,:2],pose[None,2],cfg,0.),pose[None,2])
    assert not road.contains(vehicle_samples(pose[None,:2],pose[None,2],cfg,cfg.margin),pose[None,2])
    result=plan(reference(),pose,[],road)
    assert not result['blocked'] and result['recovering']
    assert result['selected']['offset']==0.
    selected=result['selected'];s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(selected['xy'],axis=0),axis=1))]
    assert road.contains(vehicle_samples(selected['xy'],selected['yaw'],cfg,0.),selected['yaw'])
    farther=s>=cfg.road_margin_recovery
    assert road.contains(vehicle_samples(selected['xy'][farther],selected['yaw'][farther],cfg,cfg.margin),selected['yaw'][farther])
    outside=pose.copy();outside[1]=-1.2
    assert plan(reference(),outside,[],road)['blocked']
    touching={'center':pose[:2].copy(),'size':np.array([1.,1.]),'yaw':0.}
    assert plan(reference(),pose,[touching],road)['blocked']
