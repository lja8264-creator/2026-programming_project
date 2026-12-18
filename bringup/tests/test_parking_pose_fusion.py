"""Native-clock alignment, gravity correction, and fixed-world paint evidence."""
from pathlib import Path
import math
import cv2
import numpy as np
import pytest
from morai_camera.parking_core import load_cameras,GroundView,marking_candidates
from morai_camera.parking_pose_fusion import AlignedPose,PoseTimeline,GroundAnchor,WorldPaintEvidence,WorldSlotTracker,bev_world_matrix

ROOT=Path(__file__).resolve().parents[1]

def pose(x=0.,y=0.,stamp=1.,yaw=0.,pitch=0.,roll=0.,generation=1):
    from scipy.spatial.transform import Rotation
    q=Rotation.from_euler('xyz',[roll,pitch,yaw]).as_quat()
    return AlignedPose(stamp,np.array([x,y,0.]),q,'world',generation)


def test_timeline_requires_brackets_and_interpolates_yaw_across_pi():
    timeline=PoseTimeline()
    a=pose(stamp=1.,yaw=math.radians(179));b=pose(x=.1,stamp=1.1,yaw=math.radians(-179))
    timeline.add(a.stamp,a.position,a.quaternion,'world',1.)
    timeline.add(b.stamp,b.position,b.quaternion,'world',1.)
    middle=timeline.at(1.05)
    assert middle.position==pytest.approx([.05,0.,0.])
    assert middle.rotation[:2,:2]==pytest.approx(np.array([[-1.,0.],[0.,-1.]]),abs=1e-6)
    with pytest.raises(ValueError):timeline.at(.99)
    with pytest.raises(ValueError):timeline.at(1.11)
    assert not timeline.add(b.stamp,b.position,b.quaternion,'world',1.)


def test_pose_discontinuity_changes_generation_and_invalid_pose_disables_alignment():
    timeline=PoseTimeline();a=pose()
    timeline.add(1.,a.position,a.quaternion,'world');old=timeline.generation
    timeline.add(1.02,[20.,0.,0.],a.quaternion,'world')
    assert timeline.generation>old and len(timeline.rows)==1
    with pytest.raises(ValueError):timeline.at(1.01)
    timeline.add(1.03,[20.,0.,0.],[0.,0.,0.,0.],'world')
    with pytest.raises(ValueError,match='INVALID_SOURCE_POSE'):timeline.at(1.02)


def test_missing_pose_interval_cannot_be_interpolated():
    timeline=PoseTimeline();a=pose()
    timeline.add(1.,a.position,a.quaternion,'world');timeline.add(1.3,a.position,a.quaternion,'world')
    with pytest.raises(ValueError,match='SOURCE_POSE_GAP'):timeline.at(1.15)


def test_pitch_roll_and_bev_world_transform_agree_on_ground():
    camera=load_cameras(ROOT/'config/parking_sensor_user_current.json')['left']
    a=pose(pitch=.02,roll=-.01);anchor=GroundAnchor(a,[0.,0.,-.4])
    b=pose(x=2.,y=-1.,stamp=1.2,yaw=.3,pitch=-.03,roll=.02)
    plane=anchor.body_plane(b);ground=GroundView(camera,plane)
    assert plane[2]==pytest.approx(-.4)
    assert np.linalg.norm(plane[:2])>.02
    pixels=np.array([[240.,220.],[300.,200.],[290.,180.]])
    body=ground.to_ground(pixels);z=np.c_[body,np.ones(3)]@plane
    world=np.c_[body,z]@b.rotation.T+b.position
    origin=np.array([-10.,-10.]);matrix=bev_world_matrix(ground,b,origin,.04)
    assert pixels@matrix[:,:2].T+matrix[:,2]==pytest.approx((world[:,:2]-origin)/.04,abs=1e-7)
    assert anchor.world_xyz(world[:,:2])==pytest.approx(world,abs=1e-7)
    assert ground.to_pixels(body)==pytest.approx(pixels)


def render_world_bay(camera,ground,vehicle_pose,anchor,polygon):
    image=np.full((camera.height,camera.width,3),80,np.uint8)
    for a,b in zip(polygon,np.roll(polygon,-1,axis=0)):
        direction=(b-a)/np.linalg.norm(b-a);normal=np.array([-direction[1],direction[0]])*.06
        xy=np.array([a+normal,b+normal,b-normal,a-normal])
        body=(anchor.world_xyz(xy)-vehicle_pose.position)@vehicle_pose.rotation
        pixels,valid=ground.project(body[:,:2])
        if valid.all():cv2.fillConvexPoly(image,np.rint(pixels).astype(np.int32),(240,240,240))
    return image


def fuse_synthetic_bay(gap=.2,closed=True):
    camera=load_cameras(ROOT/'config/parking_sensor_user_current.json')['left']
    anchor=GroundAnchor(pose(x=-.5),[0.,0.,-.4]);bank=WorldPaintEvidence();results=[];raw_complete=0
    polygon=np.array([[0.,2.],[5.,2.],[5.,4.5],[0.,4.5]])
    for i in range(16):
        p=pose(x=-.5+i*.28,stamp=1+i*gap)
        ground=GroundView(camera,anchor.body_plane(p));image=render_world_bay(camera,ground,p,anchor,polygon)
        if not closed:
            # Remove the right end in world paint before testing; use an image
            # rendered from three observed sides, never inferred closure.
            image=np.full_like(image,80)
            for j in (0,2,3):
                a,b=polygon[j],polygon[(j+1)%4];direction=(b-a)/np.linalg.norm(b-a);n=np.array([-direction[1],direction[0]])*.06
                xy=np.array([a+n,b+n,b-n,a-n]);body=(anchor.world_xyz(xy)-p.position)@p.rotation
                pixels,valid=ground.project(body[:,:2])
                if valid.all():cv2.fillConvexPoly(image,np.rint(pixels).astype(np.int32),(240,240,240))
        _,paint=ground.warp(image)
        raw_complete+=sum(c['extent_complete'] and all(c['observed_edges']) for c in marking_candidates(paint,valid_mask=ground.valid))
        output=bank.update_world(paint,ground.valid,np.zeros_like(paint),p.stamp,ground,p)
        if output is not None:
            for c in bank.local_candidates(ground,p):
                c=bank.verify(c)
                if c['temporal_verified']:results.append(c)
    return bank,results,raw_complete


def test_fixed_world_fuses_naturally_cropped_camera_views():
    bank,results,complete=fuse_synthetic_bay()
    assert complete==0  # No input image contains the entire closed bay.
    assert results and all(c['temporal_verified'] for c in results)
    corners=np.array(results[-1]['world_corners'])
    assert corners.mean(0)==pytest.approx([2.5,3.25],abs=.15)
    assert results[-1]['viewpoint_span_m']>.3
    assert results[-1]['occupancy']=='UNKNOWN'  # Old visible ground is not fresh vacancy.


def test_absolute_pose_fusion_survives_image_gaps_without_inventing_edges():
    _,results,_=fuse_synthetic_bay(gap=.55)
    assert results
    _,opened,_=fuse_synthetic_bay(closed=False)
    assert opened and all(c['open_ends_verified'] and sum(c['observed_edges'])==3 for c in opened)


def test_world_track_keeps_id_through_partial_views_and_rejects_adjacent_merge():
    tracker=WorldSlotTracker();full=np.array([[0.,0.],[5.,0.],[5.,2.5],[0.,2.5]])
    def candidate(complete):return dict(polygon_bev=full.copy(),confidence=.9,extent_complete=complete,observed_edges=[True]*4)
    partial=full.copy();partial[[1,2],0]=3.
    first=tracker.update([candidate(False)],1.,[partial])[0]
    for stamp in (1.2,1.4,1.6):last=tracker.update([candidate(True)],stamp,[full])[0]
    assert first['id']==last['id'] and last['state']=='MARKING_CONFIRMED'
    neighbour=full+[0.,2.5]
    result=tracker.update([candidate(True),candidate(True)],1.8,[full,neighbour])
    assert len(result)==2 and result[0]['id']!=result[1]['id']
    assert tracker.update([],2.,[])==[]
    recovered=tracker.update([candidate(True)],3.,[full])[0]
    assert recovered['id']==last['id']


def test_reobserved_four_edges_keep_id_but_unseen_caps_expire_and_vacancy_stays_unknown():
    camera=load_cameras(ROOT/'config/parking_sensor_user_current.json')['left']
    initial=pose(x=1.,y=-2.);anchor=GroundAnchor(initial,[0.,0.,-.4])
    bank=WorldPaintEvidence();tracker=WorldSlotTracker()
    polygon=np.array([[0.,2.],[5.,2.],[5.,4.5],[0.,4.5]])
    for stamp in (1.,1.2,1.4):
        p=pose(x=1.,y=-2.,stamp=stamp);g=GroundView(camera,anchor.body_plane(p))
        im=render_world_bay(camera,g,p,anchor,polygon);_,mask=g.warp(im)
        bank.update_world(mask,g.valid,np.zeros_like(mask),stamp,g,p)
        body=(anchor.world_xyz(polygon)-p.position)@p.rotation
        c=dict(polygon_bev=g.to_pixels(body[:,:2]),confidence=1.,extent_complete=True,
            observed_edges=[True]*4,painted_edges=4,width_m=2.5,depth_m=5.)
        old=tracker.update([c],stamp,[polygon])[0]
    assert old['state']=='MARKING_CONFIRMED'
    p=pose(x=1.,stamp=3.);g=GroundView(camera,anchor.body_plane(p))
    im=render_world_bay(camera,g,p,anchor,polygon);_,mask=g.warp(im)
    bank.update_world(mask,g.valid,np.zeros_like(mask),3.,g,p)
    rechecked=tracker.reobserved(3.,g,p,anchor,bank,mask,g.valid)
    assert rechecked and rechecked[0]['occupancy']=='UNKNOWN'
    current=tracker.update(rechecked,3.,[polygon])[0]
    assert current['id']==old['id'] and current['temporal_verified']
    assert current['observation_source']=='POSE_PAINT_RECHECK'
    assert tracker.tracks[0]['geometry_stamp']==pytest.approx(1.4)
    assert not tracker.reobserved(3.1,g,p,anchor,bank,np.zeros_like(mask),g.valid)
    assert not tracker.reobserved(3.1,g,p,anchor,bank,np.full_like(mask,255),g.valid)
    assert not tracker.reobserved(10.,g,p,anchor,bank,mask,g.valid)


def test_ros_adapter_uses_native_pose_for_partial_views_and_stops_on_pose_loss():
    import rclpy
    from std_msgs.msg import String
    from types import SimpleNamespace
    from morai_camera.parking_detector import ParkingDetector
    rclpy.init();node=ParkingDetector(ROOT/'config/parking_sensor_user_current.json',display=False,
        excluded_camera_ids=(1,5,6,8),ground_plane=[0.,0.,-.4],pose_fusion=True)
    output=[];node.publisher=SimpleNamespace(publish=lambda m:output.append(json.loads(m.data)))
    import json
    camera=node.streams['left']['model'];anchor=GroundAnchor(pose(x=-.5),[0.,0.,-.4])
    polygon=np.array([[0.,2.],[5.,2.],[5.,4.5],[0.,4.5]])
    base=1793870000.
    try:
        for i in range(18):
            stamp=base+i*.2;p=pose(x=-.5+i*.28,stamp=stamp);ground=GroundView(camera,anchor.body_plane(p))
            image=render_world_bay(camera,ground,p,anchor,polygon)
            msg=node.bridge.cv2_to_imgmsg(image,'bgr8');ns=round(stamp*10**9)
            msg.header.stamp.sec,msg.header.stamp.nanosec=divmod(ns,10**9)
            node.pose_history.add(stamp-.01,p.position,p.quaternion,'world',1.4)
            node.pose_history.add(stamp+.01,p.position,p.quaternion,'world',1.4)
            node.on_timing(String(data=json.dumps(dict(camera='left',source_stamp_ns=ns,stamp_basis='MORAI_PACKET_SOURCE_EPOCH_SEC_NSEC'))))
            node.get_clock=lambda stamp=stamp:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=round((stamp+.05)*10**9)))
            node.receive(node.streams['left'],msg);node.process()
        fused=[s for p in output for s in p['slots'] if s['temporal_verified'] and s['state']=='MARKING_CONFIRMED']
        assert fused and all(s['alignment_source']=='SOURCE_TIME_VEHICLE_POSE' for s in fused)
        assert len({s['id'] for s in fused})==1
        last_stamp=stamp
        stamp+=.2;ns=round(stamp*10**9);msg.header.stamp.sec,msg.header.stamp.nanosec=divmod(ns,10**9)
        node.on_timing(String(data=json.dumps(dict(camera='left',source_stamp_ns=ns,stamp_basis='MORAI_PACKET_SOURCE_EPOCH_SEC_NSEC'))))
        node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=round((stamp+.05)*10**9)))
        node.receive(node.streams['left'],msg);node.process()
        assert all(s['input_stamp_sec']==pytest.approx(last_stamp) for s in output[-1]['slots'])
        node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=round((stamp+.2)*10**9)))
        node.process()
        assert output[-1]['slots']==[]
        assert output[-1]['cameras']['left']['timing_wait_reason'] in ('WAIT_BRACKETED_SOURCE_POSE','SOURCE_POSE_STALE')
        assert 'front' not in node.streams
    finally:node.destroy_node();rclpy.shutdown()


def test_three_edges_do_not_become_full_bay_and_confirmed_geometry_cannot_walk_along_row():
    tracker=WorldSlotTracker();poly=np.array([[0.,0.],[5.,0.],[5.,2.5],[0.,2.5]])
    c=dict(polygon_bev=poly.copy(),confidence=1.,extent_complete=True,observed_edges=[True,True,True,False])
    for i in range(4):out=tracker.update([c],1+i*.2,[poly])
    assert out[0]['state']=='PARTIAL_MARKING'
    c['observed_edges']=[True]*4
    for i in range(4):out=tracker.update([c],2+i*.2,[poly])
    known=out[0]['id'];assert out[0]['state']=='MARKING_CONFIRMED'
    shifted=poly+[1.,0.]
    bad=dict(c,polygon_bev=shifted.copy())
    out=tracker.update([bad],3.,[shifted])
    assert not any(t['id']==known and t['state']=='MARKING_CONFIRMED' and np.linalg.norm(np.mean(t['world_corners'],0)-poly.mean(0))>.35 for t in out)
    original=next(t for t in tracker.tracks if t['id']==known)
    assert original['estimate']==pytest.approx(poly)


def test_source_io_receives_pose_while_main_inference_loop_is_not_spinning():
    import rclpy,time
    from nav_msgs.msg import Odometry
    from morai_camera.parking_detector import ParkingDetector
    rclpy.init();node=ParkingDetector(ROOT/'config/parking_sensor_user_current.json',display=False,
        excluded_camera_ids=(1,5,6,8),ground_plane=[0.,0.,-.4],pose_fusion=True)
    sender=rclpy.create_node('source_pose_io_probe')
    pub=sender.create_publisher(Odometry,'/localization/source_kinematic_state',20)
    try:
        deadline=time.monotonic()+2
        while pub.get_subscription_count()==0 and time.monotonic()<deadline:time.sleep(.01)
        assert pub.get_subscription_count()>0
        for i in range(8):
            msg=Odometry();msg.header.stamp=sender.get_clock().now().to_msg()
            msg.header.frame_id='world';msg.child_frame_id='base_link';msg.pose.pose.orientation.w=1.
            msg.pose.pose.position.x=i*.005;msg.twist.twist.linear.x=.25
            pub.publish(msg);time.sleep(.02)
        assert len(node.pose_history.rows)==0
        assert node.source_events.qsize()>=5
        node.drain_source()
        assert len(node.pose_history.rows)>=5
        assert sender.get_clock().now().nanoseconds/1e9-node.pose_history.rows[-1].stamp<.1
    finally:sender.destroy_node();node.destroy_node();rclpy.shutdown()


def test_open_end_proof_rejects_unobserved_ground_and_faint_line_continuation():
    bank,results,_=fuse_synthetic_bay(closed=False)
    assert results
    polygon=np.array(results[-1]['world_corners']);grid=(polygon-bank.origin)/bank.resolution
    edges=results[-1]['observed_edges']
    assert bank.open_end_evidence(grid,edges)[0]
    saved=bank.endpoint_seen.copy();bank.endpoint_seen[:]=0
    assert not bank.open_end_evidence(grid,edges)[0]
    bank.endpoint_seen=saved
    # Faint continuing paint has zero consecutive background observations;
    # it cannot be mistaken for the ends of the two parking-side lines.
    bank.endpoint_background[:]=0
    assert not bank.open_end_evidence(grid,edges)[0]


def test_weak_paint_exposes_dark_continuation_without_becoming_new_geometry():
    camera=load_cameras(ROOT/'config/parking_sensor_user_current.json')['left']
    ground=GroundView(camera,[0.,0.,-.4])
    image=np.full((480,640,3),45,np.uint8)
    cv2.line(image,(200,150),(200,350),(120,120,120),5)
    _,strong,weak,reliable=ground.warp(image,include_weak=True)
    assert not strong.any() and weak.any()
    assert reliable.any()


def test_dense_weak_texture_cannot_validate_a_wrong_pose_projection():
    camera=load_cameras(ROOT/'config/parking_sensor_user_current.json')['left']
    p=pose(x=1.,y=-2.);anchor=GroundAnchor(p,[0.,0.,-.4]);bank=WorldPaintEvidence()
    polygon=np.array([[0.,2.],[5.,2.],[5.,4.5],[0.,4.5]])
    ground=GroundView(camera,anchor.body_plane(p));image=render_world_bay(camera,ground,p,anchor,polygon)
    _,paint=ground.warp(image)
    for stamp in (1.,1.2):
        q=pose(x=1.,y=-2.,stamp=stamp)
        assert bank.update_world(paint,ground.valid,np.zeros_like(paint),stamp,ground,q) is not None
    wrong=pose(x=1.8,y=-2.,stamp=1.4)
    out=bank.update_world(paint,ground.valid,np.zeros_like(paint),1.4,ground,wrong,weak_paint=np.full_like(paint,255))
    assert out is None and bank.status=='POSE_PAINT_ALIGNMENT_UNCERTAIN'
    assert bank.alignment_raw_score>.9 and bank.alignment_score<.6


def test_small_measurement_steps_cannot_walk_a_confirmed_slot_into_another_space():
    tracker=WorldSlotTracker();poly=np.array([[0.,0.],[5.,0.],[5.,2.5],[0.,2.5]])
    c=dict(polygon_bev=poly.copy(),confidence=1.,extent_complete=True,observed_edges=[True]*4)
    for i in range(3):known=tracker.update([c],1+i*.2,[poly])[0]['id']
    for i in range(1,21):
        shifted=poly+[i*.05,0.]
        result=tracker.update([dict(c,polygon_bev=shifted.copy())],1.4+i*.2,[shifted])
        for item in result:
            if item['id']==known and item['state']=='MARKING_CONFIRMED':
                assert np.linalg.norm(np.mean(item['world_corners'],0)-poly.mean(0))<=.35


@pytest.mark.parametrize('faint_continuation',[False,True])
def test_stationary_open_bay_checks_actual_stripe_tips_without_requiring_outside_start(faint_continuation):
    camera=load_cameras(ROOT/'config/parking_sensor_user_current.json')['left']
    p=pose(x=1.,y=-2.);anchor=GroundAnchor(p,[0.,0.,-.4]);bank=WorldPaintEvidence();results=[]
    polygon=np.array([[0.,2.],[5.,2.],[5.,4.5],[0.,4.5]])
    for i in range(6):
        q=pose(x=1.,y=-2.,stamp=1+i*.2);g=GroundView(camera,anchor.body_plane(q))
        image=np.full((480,640,3),80,np.uint8)
        for j in (0,2,3):
            a,b=polygon[j],polygon[(j+1)%4];direction=(b-a)/np.linalg.norm(b-a);n=np.array([-direction[1],direction[0]])*.06
            xy=np.array([a+n,b+n,b-n,a-n]);body=(anchor.world_xyz(xy)-q.position)@q.rotation
            pixels,valid=g.project(body[:,:2]);assert valid.all()
            cv2.fillConvexPoly(image,np.rint(pixels).astype(np.int32),(240,240,240))
        if faint_continuation:
            for y in (2.,4.5):
                xy=np.array([[5.,y-.06],[6.,y-.06],[6.,y+.06],[5.,y+.06]])
                body=(anchor.world_xyz(xy)-q.position)@q.rotation
                pixels,valid=g.project(body[:,:2]);assert valid.all()
                cv2.fillConvexPoly(image,np.rint(pixels).astype(np.int32),(120,120,120))
        _,strong,weak,reliable=g.warp(image,include_weak=True)
        output=bank.update_world(strong,g.valid,np.zeros_like(strong),q.stamp,g,q,weak,reliable)
        if output is not None:
            results.extend(bank.verify(c) for c in bank.local_candidates(g,q))
    assert bank.viewpoint_span==0.
    assert any(c.get('open_ends_verified') and c['temporal_verified'] for c in results)==(not faint_continuation)


def test_local_side_recheck_holds_known_geometry_but_global_uncertainty_cannot_assert_vacancy():
    camera=load_cameras(ROOT/'config/parking_sensor_user_current.json')['left']
    p=pose(x=1.,y=-2.);anchor=GroundAnchor(p,[0.,0.,-.4]);bank=WorldPaintEvidence();tracker=WorldSlotTracker()
    polygon=np.array([[0.,2.],[5.,2.],[5.,4.5],[0.,4.5]])
    for stamp in (1.,1.2,1.4):
        q=pose(x=1.,y=-2.,stamp=stamp);g=GroundView(camera,anchor.body_plane(q))
        image=render_world_bay(camera,g,q,anchor,polygon);_,mask=g.warp(image)
        bank.update_world(mask,g.valid,np.zeros_like(mask),stamp,g,q)
        body=(anchor.world_xyz(polygon)-q.position)@q.rotation
        c=dict(polygon_bev=g.to_pixels(body[:,:2]),confidence=1.,extent_complete=True,
            observed_edges=[True]*4,painted_edges=4,width_m=2.5,depth_m=5.)
        last=tracker.update([c],stamp,[polygon])[0]
    assert last['state']=='MARKING_CONFIRMED'
    bank.status='POSE_PAINT_ALIGNMENT_UNCERTAIN'
    out=tracker.reobserved(1.6,g,q,anchor,bank,mask,g.valid)
    assert out and out[0]['temporal_verified'] and out[0]['occupancy']=='UNKNOWN'
    assert not tracker.reobserved(1.6,g,q,anchor,bank,np.zeros_like(mask),g.valid)
