import math,numpy as np
from morai_navigation.lattice_core import driving_plan,LatticeConfig,collides
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.follower_core import Follower
from morai_navigation.speed_profile import local_speed_limit

def test_thirty_kmh_approach_avoids_and_rejoins_with_bounded_acceleration():
    rows=[{'idx':'a','points':[[-10.,0.,0.],[200.,0.,0.]],'width_start':3.5,'width_end':3.5,'can_move_left_lane':True,'left_lane_change_dst_link_idx':'b'},{'idx':'b','points':[[-10.,3.5,0.],[200.,3.5,0.]],'width_start':3.5,'width_end':3.5}]
    road=LatticeRoad(rows,['a']);ref=np.column_stack([np.arange(0.,181.,.5),np.zeros(362)]);obs=[{'center':np.array([40.,0.]),'size':np.array([4.,1.8]),'yaw':0.}]
    cfg=LatticeConfig(horizon=45.);pose=np.array([5.,0.,0.,30/3.6]);progress=None;offset=0.;committed=None;avoiding=False;follower=None;maxy=0.
    for step in range(1200):
     if step%2==0:
      result=driving_plan(ref,pose,obs,road,cfg,progress,offset,committed,avoiding)
      assert not result['blocked'],('blocked',step,pose,[(p['offset'],p['reason']) for p in result['paths']])
      if result['finished']:break
      p=result['selected'];committed=p;progress=result['station'];offset=p['offset'];avoiding=result['avoidance_active'];steer=follower.steer if follower else 0.
      follower=Follower(np.column_stack([p['xy'],np.zeros(len(p['xy'])),np.ones(len(p['xy']))]),30.,sign=1);follower.steer=steer;cap=local_speed_limit(p['xy'],30,result['terminal'])
     speed,steer,stop=follower.command(pose,1,.05);assert not stop,(step,pose,follower.reason)
     target=min(speed,cap)/3.6;v=np.clip(target,pose[3]-2*.05,pose[3]+1*.05);tire=steer*math.radians(36.25)
     pose[0]+=v*math.cos(pose[2])*.05;pose[1]+=v*math.sin(pose[2])*.05;pose[2]+=v/2.7*math.tan(tire)*.05;pose[3]=v;maxy=max(maxy,pose[1])
     assert not collides(pose[None,:2],pose[None,2],obs,cfg),('collision',step,pose)
     if pose[0]>65 and abs(pose[1])<.3:break
    assert pose[0]>65 and maxy>2.5


def test_default_25m_preview_with_braking_guard_avoids_front_car_and_returns():
    from morai_common.safety import braking_envelope
    rows=[{'idx':'a','points':[[-10.,0.,0.],[200.,0.,0.]],'width_start':3.5,'width_end':3.5,'can_move_left_lane':True,'left_lane_change_dst_link_idx':'b'},
          {'idx':'b','points':[[-10.,3.5,0.],[200.,3.5,0.]],'width_start':3.5,'width_end':3.5}]
    road=LatticeRoad(rows,['a']);ref=np.column_stack([np.arange(0.,181.,.5),np.zeros(362)])
    obs=[{'center':np.array([40.,0.]),'size':np.array([4.4,2.2]),'yaw':0.,'velocity_uncertainty':.05}]
    cfg=LatticeConfig();pose=np.array([0.,0.,0.,30/3.6]);progress=None;offset=0.
    committed=None;avoiding=False;follower=None;curvature=0.;maxy=0.;first_avoid=None
    for step in range(1400):
        if step%2==0:
            result=driving_plan(ref,pose,obs,road,cfg,progress,offset,committed,avoiding)
            assert not result['blocked'],(step,pose,[(p['offset'],p['reason']) for p in result['paths']])
            if result['finished']:break
            chosen=result['selected'];committed=chosen;progress=result['station'];offset=chosen['offset']
            avoiding=result['avoidance_active']
            if avoiding and first_avoid is None:first_avoid=float(pose[0])
            previous_steer=follower.steer if follower else 0.
            follower=Follower(np.column_stack([chosen['xy'],np.zeros(len(chosen['xy'])),np.ones(len(chosen['xy']))]),30.,sign=1)
            follower.steer=previous_steer
            cap=local_speed_limit(chosen['xy'],15. if avoiding else 30.,result['terminal'])
        _,steer,stop=follower.command(pose,1,.05)
        assert not stop,(step,pose,follower.reason)
        guard=braking_envelope(pose,obs,cfg,cap/3.6,curvature,sensor_age=.08)
        assert not guard['emergency'],(step,pose,guard)
        target=min(cap/3.6,guard['speed_cap_mps'])
        speed=float(np.clip(target,pose[3]-2*.05,pose[3]+2*.05))
        curvature=math.tan(steer*math.radians(36.25))/2.7
        pose[0]+=speed*math.cos(pose[2])*.05;pose[1]+=speed*math.sin(pose[2])*.05
        pose[2]+=speed*curvature*.05;pose[3]=speed;maxy=max(maxy,pose[1])
        assert not collides(pose[None,:2],pose[None,2],obs,cfg),(step,pose)
        if pose[0]>65. and abs(pose[1])<.3:break
    assert first_avoid is not None and first_avoid<15.
    assert pose[0]>65. and abs(pose[1])<.3 and maxy>2.5
