"""Parking paint recognition: visual positives, confusing markings, freshness."""
import copy
import json
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from morai_camera.parking_core import load_cameras, GroundView, EvidenceTracker, marking_candidates


def paint(kind='u'):
    mask = np.zeros((300,500),np.uint8)
    if kind=='crosswalk':
        for y in range(60,230,20):
            cv2.rectangle(mask,(160,y),(230,y+9),255,-1)
        return mask
    if kind=='filled':
        cv2.rectangle(mask,(160,70),(223,195),255,-1)
        return mask
    width = 110 if kind=='wide' else 63
    cv2.line(mask,(160,70),(160,195),255,3)
    if kind!='one':
        cv2.line(mask,(160+width,70),(160+width,195),255,3)
    if kind not in ('lanes','one'):
        cv2.line(mask,(160,195),(160+width,195),255,3)
    if kind=='box':
        cv2.line(mask,(160,70),(223,70),255,3)
    if kind=='two':
        cv2.line(mask,(286,70),(286,195),255,3)
        cv2.line(mask,(223,195),(286,195),255,3)
    if kind=='broken':
        mask[120:126,158:164] = 0
    if kind=='occluded':
        mask[95:160,155:167] = 0
    if kind=='rotated':
        mask = cv2.warpAffine(mask,cv2.getRotationMatrix2D((200,140),25,1),(500,300))
    return mask


@pytest.mark.parametrize('kind,edges',[('u',3),('box',4),('broken',3),('rotated',3)])
def test_detects_supported_slot_outline_including_open_and_rotated(kind,edges):
    candidates = marking_candidates(paint(kind))
    assert len(candidates)==1
    c = candidates[0]
    assert c['painted_edges']==edges and sum(c['observed_edges'])==edges
    assert c['width_m']==pytest.approx(2.52,abs=.15)
    assert c['depth_m']==pytest.approx(5.,abs=.2)


@pytest.mark.parametrize('kind',['lanes','one','crosswalk','wide','filled','occluded'])
def test_rejects_roads_crossings_bad_size_and_missing_evidence(kind):
    assert marking_candidates(paint(kind))==[]


def test_neighboring_bays_are_separate_not_one_large_rectangle():
    candidates = marking_candidates(paint('two'))
    assert len(candidates)==2
    assert all(c['width_m']==pytest.approx(2.52,abs=.15) for c in candidates)


def test_empty_or_noisy_image_has_no_rectangle():
    assert marking_candidates(np.zeros((300,500),np.uint8))==[]
    rng = np.random.default_rng(7)
    assert marking_candidates((rng.random((300,500))>.997).astype(np.uint8)*255)==[]


@pytest.mark.parametrize('angle',[30,45,60,120,135,150])
@pytest.mark.parametrize('closed',[False,True])
def test_skewed_parking_bays_keep_their_real_end_angle(angle,closed):
    # Skew the end itself, rather than merely rotating a rectangular U.
    shift=63/np.tan(np.deg2rad(angle))
    corners=np.array([[240,180],[240,305],[303,305+shift],[303,180+shift]])
    mask=np.zeros((600,600),np.uint8)
    for i in ([0,1,2,3] if closed else [0,1,2]):
        cv2.line(mask,tuple(np.rint(corners[i]).astype(int)),
                 tuple(np.rint(corners[(i+1)%4]).astype(int)),255,3)
    candidates=marking_candidates(mask)
    assert len(candidates)==1
    c=candidates[0]
    assert c['width_m']==pytest.approx(2.52,abs=.15)
    assert c['depth_m']==pytest.approx(5.,abs=.3)
    assert c['painted_edges']==(4 if closed else 3)
    expected=np.zeros_like(mask);actual=np.zeros_like(mask)
    cv2.fillConvexPoly(expected,np.rint(corners).astype(np.int32),255)
    cv2.fillConvexPoly(actual,np.rint(c['polygon_bev']).astype(np.int32),255)
    intersection=cv2.countNonZero(cv2.bitwise_and(expected,actual))
    union=cv2.countNonZero(cv2.bitwise_or(expected,actual))
    assert intersection/union > .85  # The output must follow the sloped paint.


def test_closed_bay_can_share_a_side_that_continues_past_its_end():
    mask=paint('box')
    cv2.line(mask,(223,195),(223,230),255,3)
    candidates=marking_candidates(mask)
    assert len(candidates)==1 and candidates[0]['painted_edges']==4
    assert candidates[0]['depth_m']==pytest.approx(5.,abs=.2)


def test_unrelated_open_end_tips_do_not_complete_skewed_slot():
    mask=paint('u')
    cv2.line(mask,(160,70),(160,25),255,3)
    assert marking_candidates(mask)==[]


@pytest.mark.parametrize('internal_boundary',[False,True])
def test_bay_clipped_at_view_boundary_is_partial_never_complete(internal_boundary):
    corners=np.array([[160,-20],[160,150],[223,213],[223,43]])
    mask=np.zeros((300,500),np.uint8);valid=np.full_like(mask,255)
    for i in [0,1,2]:
        cv2.line(mask,tuple(corners[i]),tuple(corners[(i+1)%4]),255,3)
    if internal_boundary:
        valid[:45]=0;mask[:45]=0
    candidates=marking_candidates(mask,valid_mask=valid)
    assert len(candidates)==1 and not candidates[0]['extent_complete']
    tracker=EvidenceTracker()
    for stamp in [1.,1.2,1.4,1.6]:
        result=tracker.update(candidates,stamp,stamp)
        assert result[0]['state']=='PARTIAL_MARKING' and result[0]['occupancy']=='UNKNOWN'


def config_file(tmp_path):
    p = tmp_path/'sensor.json'
    c = dict(m_SensorUniqueID=6,pos=dict(x=0,y=0,z=1),rot=dict(roll=0,pitch=30,yaw=0),
        cc=dict(cameraType=0,lensDistortion=[0,0,0],cameraResWidth=640,cameraResHeight=480,
                focalLengthpixel=320,principalPoint=dict(x=320,y=240)))
    p.write_text(json.dumps(dict(cameraList=[c])))
    return p,c


def test_ground_projection_excludes_sky_and_has_known_scale_and_axes(tmp_path):
    p,c = config_file(tmp_path)
    model = load_cameras(p)['right']
    # Optical axis pitched 30 degrees down intersects z=0 at sqrt(3) m forward.
    pixels,visible = model.project([[np.sqrt(3),0],[np.sqrt(3),1],[-2,0]])
    assert pixels[0]==pytest.approx([320,240],abs=1e-6)
    assert pixels[1,0] < 320 and visible.tolist()==[True,True,False]
    ground = GroundView(model)
    assert ground.to_ground([[250,275]])[0]==pytest.approx([1,0])
    with pytest.raises(ValueError,match='resolution'):
        ground.warp(np.zeros((240,320,3),np.uint8))
    bev,mask = ground.warp(np.full((480,640,3),255,np.uint8))
    assert not np.any(mask[ground.valid==0])


def test_yellow_hatching_is_not_white_slot_paint(tmp_path):
    p,c = config_file(tmp_path)
    ground = GroundView(load_cameras(p)['right'])
    yellow = np.full((480,640,3),(0,220,255),np.uint8)
    _,mask = ground.warp(yellow)
    assert not mask.any()


def test_bright_asphalt_does_not_swallow_camera_parking_paint(tmp_path):
    p,c=config_file(tmp_path)
    camera=load_cameras(p)['right'];ground=GroundView(camera)
    frame=np.full((480,640,3),180,np.uint8)
    corners=np.array([[2.2,-1.26],[6.8,-1.26],[6.8,1.26],[2.2,1.26]])
    for a,b in zip(corners,np.roll(corners,-1,axis=0)):
        direction=b-a;direction/=np.linalg.norm(direction)
        normal=np.array([-direction[1],direction[0]])*.06
        pixels,valid=camera.project([a+normal,b+normal,b-normal,a-normal])
        assert valid.all()
        cv2.fillConvexPoly(frame,np.rint(pixels).astype(np.int32),(230,230,230))
    _,mask=ground.warp(frame)
    candidates=marking_candidates(mask)
    assert len(candidates)==1
    assert candidates[0]['width_m']==pytest.approx(2.52,abs=.2)
    _,empty=ground.warp(np.full_like(frame,180))
    assert not empty.any() and marking_candidates(empty)==[]


@pytest.mark.parametrize('fault',['distortion','depth','camera_type'])
def test_rejects_unsupported_camera_calibration(tmp_path,fault):
    p,c = config_file(tmp_path)
    if fault=='distortion':c['cc']['lensDistortion'][0]=.1
    elif fault=='depth':c['pos']['z']=0
    else:c['cc']['cameraType']=2
    p.write_text(json.dumps(dict(cameraList=[c])))
    with pytest.raises(ValueError):load_cameras(p)


def test_temporal_confirmation_needs_distinct_frames_and_never_asserts_vacancy():
    t = EvidenceTracker();c = marking_candidates(paint())
    assert t.update(c,1.,1.)[0]['state']=='CANDIDATE'
    assert t.update(c,1.,1.1)==[]
    assert t.update(c,1.2,1.2)[0]['observations']==2
    last = t.update(c,1.4,1.4)[0]
    assert last['state']=='MARKING_CONFIRMED' and last['occupancy']=='UNKNOWN'
    assert t.update([],1.6,1.6)==[]
    assert t.update(c,1.8,1.8)[0]['state']=='MARKING_CONFIRMED'
    assert t.update([],2.,2.)==[]
    assert t.update([],2.6,2.6)==[]
    assert t.update(c,2.8,2.8)[0]['state']=='CANDIDATE'


@pytest.mark.parametrize('stamp,now',[(1.,2.),(2.,1.),(float('nan'),1.)])
def test_invalid_timestamp_clears_old_evidence(stamp,now):
    t = EvidenceTracker();c = marking_candidates(paint())
    t.update(c,1.,1.)
    assert t.update(c,stamp,now)==[] and not t.tracks
    assert t.update(c,3.,3.)[0]['observations']==1


def test_clock_rollback_gap_and_geometry_change_require_new_evidence():
    t = EvidenceTracker();c = marking_candidates(paint())
    t.update(c,1.,1.);t.update(c,1.2,1.2)
    assert t.update(c,1.1,1.3)==[]
    assert t.update(c,1.4,1.4)[0]['observations']==1
    assert t.update(c,2.4,2.4)[0]['observations']==1
    shifted = copy.deepcopy(c);shifted[0]['polygon_bev'] += np.array([50,0])
    assert t.update(shifted,2.6,2.6)[0]['observations']==1


def test_ros_adapter_clears_stale_output_and_has_no_vehicle_command_publishers(tmp_path):
    import rclpy
    from morai_camera.parking_detector import ParkingDetector
    from sensor_msgs.msg import Image
    rclpy.init()
    p,c = config_file(tmp_path)
    node = ParkingDetector(p,display=False)
    messages=[];statuses=[]
    node.publisher = SimpleNamespace(publish=lambda m:messages.append(json.loads(m.data)))
    node.status_publisher = SimpleNamespace(publish=lambda m:statuses.append(json.loads(m.data)))
    try:
        s = node.streams['right']
        good = node.bridge.cv2_to_imgmsg(np.zeros((480,640,3),np.uint8),encoding='bgr8')
        good.header.stamp = node.get_clock().now().to_msg()
        node.receive(s,good);node.process()
        assert statuses[-1]['cameras']['right']['status']=='LIVE'
        assert not messages[-1]['ready_for_planning'] and not messages[-1]['occupancy_available']
        # A duplicate delivered later does not refresh the monotonic receive time.
        before=s['received'];node.receive(s,good);assert s['received']==before
        s['slots']=[dict(state='MARKING_CONFIRMED')]
        s['received']=time.monotonic()-1.
        node.process()
        assert messages[-1]['slots']==[] and statuses[-1]['cameras']['right']['status']=='STALE_CAMERA'
        # Wrong-resolution frames are rejected explicitly, not resized with incorrect geometry.
        bad=node.bridge.cv2_to_imgmsg(np.zeros((240,320,3),np.uint8),encoding='bgr8')
        bad.header.stamp=node.get_clock().now().to_msg();node.receive(s,bad);node.process()
        assert 'resolution' in statuses[-1]['cameras']['right']['status']
        assert s['rejected']==1
        own_topics=[p.topic_name for p in node.publishers]
        assert not any('cmd' in topic or 'goal' in topic or 'control' in topic for topic in own_topics)
        # Manual sensor edits must clear output, even with fresh camera input.
        original=p.read_text();c['pos']['z']=float(c['pos']['z'])+.2
        p.write_text(json.dumps(dict(cameraList=[c])))
        node.last_sensor_check=0.
        s['slots']=[dict(state='MARKING_CONFIRMED')]
        node.receive(s,good);node.process()
        assert not messages[-1]['slots']
        assert statuses[-1]['cameras']['right']['status']=='SENSOR_PRESET_CHANGED_RESTART_RECOGNITION'
        p.write_text(original);node.last_sensor_check=0.;node.process()
        assert statuses[-1]['cameras']['right']['status']=='SENSOR_PRESET_CHANGED_RESTART_RECOGNITION'
    finally:
        node.destroy_node();rclpy.shutdown()


def test_isolated_ros_images_produce_confirmed_marks_then_expire_over_dds(tmp_path):
    """Exercise actual ROS image subscriptions/output, never the live domain."""
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from morai_camera.parking_detector import ParkingDetector
    p,c = config_file(tmp_path)
    camera = load_cameras(p)['right']
    # Render known ground paint into a camera image, rather than bypassing vision.
    frame = np.full((480,640,3),70,np.uint8)
    corners = np.array([[2.2,-1.26],[6.8,-1.26],[6.8,1.26],[2.2,1.26]])
    for a,b in zip(corners,np.roll(corners,-1,axis=0)):
        direction = b-a;direction /= np.linalg.norm(direction)
        normal = np.array([-direction[1],direction[0]])*.06
        pixels,valid = camera.project([a+normal,b+normal,b-normal,a-normal])
        assert valid.all()
        cv2.fillConvexPoly(frame,np.rint(pixels).astype(np.int32),(255,255,255))
    rclpy.init()
    detector = ParkingDetector(p,display=False)
    probe = rclpy.create_node('parking_isolated_image_probe')
    output=[]
    publisher = probe.create_publisher(Image,'/parking/camera/right/image_raw',qos_profile_sensor_data)
    subscription = probe.create_subscription(String,'/parking/slots',lambda m:output.append(json.loads(m.data)),1)
    executor = SingleThreadedExecutor();executor.add_node(probe);executor.add_node(detector)
    try:
        deadline=time.monotonic()+6.;last_send=0.
        while time.monotonic()<deadline:
            if time.monotonic()-last_send>=.08:
                msg=detector.bridge.cv2_to_imgmsg(frame,encoding='bgr8')
                msg.header.stamp=probe.get_clock().now().to_msg();msg.header.frame_id='test_camera'
                publisher.publish(msg);last_send=time.monotonic()
            executor.spin_once(timeout_sec=.01)
            if output and any(s['state']=='MARKING_CONFIRMED' for s in output[-1]['slots']):
                break
        assert output and len(output[-1]['slots'])==1
        mark=output[-1]['slots'][0]
        assert mark['state']=='MARKING_CONFIRMED' and mark['occupancy']=='UNKNOWN'
        assert mark['width_estimate_m']==pytest.approx(2.52,abs=.2)
        assert mark['depth_estimate_m']==pytest.approx(4.6,abs=.3)
        assert not output[-1]['ready_for_planning']
        preview=output[-1]['target_preview']
        assert preview['selected_preview']['id']==mark['id']
        assert preview['selected_preview']['distance_estimate_m']>0
        assert preview['parkable_target'] is None and not preview['ready_for_parking']
        deadline=time.monotonic()+1.2
        while time.monotonic()<deadline:
            executor.spin_once(timeout_sec=.02)
        assert output[-1]['slots']==[]
        assert output[-1]['target_preview']['selected_preview'] is None
        assert output[-1]['cameras']['right']['status']=='STALE_CAMERA'
    finally:
        executor.shutdown();probe.destroy_node();detector.destroy_node();rclpy.shutdown()


def test_downward_wide_left_camera_keeps_visible_upper_ground_and_close_bay():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    profile=root/'config/parking_sensor_left_side.json'
    camera=load_cameras(profile)['left'];ground=GroundView(camera)
    # A downward-facing camera can see valid ground above 23% of the image.
    # Rejecting those pixels discards the actual far paint of nearby bays.
    u,v=np.meshgrid(np.arange(ground.width),np.arange(ground.height))
    points=ground.to_ground(np.stack((u,v),-1).reshape(-1,2))
    pixels,front=camera.project(points)
    upper=front&(pixels[:,0]>2)&(pixels[:,0]<camera.width-2)&(pixels[:,1]>2)&(pixels[:,1]<camera.height*.23)
    assert np.count_nonzero(upper)>1000
    assert np.all(ground.valid.reshape(-1)[upper]>0)
    # A 2.6 x 5 m bay beside the camera. The new geometry sees all four.
    # Parallel bays can still require motion; do not trade body visibility
    # for fitting a long parallel bay in a single image.
    polygon=np.array([[-.208,1.8],[-.208,6.8],[2.392,6.8],[2.392,1.8]])
    def visible(model):
        model.position[2]+=.4  # Flat reference plane z=-0.4, not a live measurement.
        p,front=model.project(polygon)
        return front&(p[:,0]>=1)&(p[:,0]<model.width-1)&(p[:,1]>=1)&(p[:,1]<model.height-1)
    assert visible(camera).all()


def test_side_camera_image_rays_stay_outside_the_vehicle():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    camera=load_cameras(root/'config/parking_sensor_left_side.json')['left']
    pixels=np.array([[0.,0.],[639.,0.],[639.,479.],[0.,479.]])
    rays=np.column_stack((pixels,np.ones(4)))@np.linalg.inv(camera.intrinsic).T@camera.optical_to_vehicle.T
    assert camera.position[1]>1.1 and camera.position[2]<=1.2
    # All rays travel outwards; wide-FOV bottom rays cannot look backwards
    # under the sensor across the car roof/door as the first preset did.
    assert np.min(rays[:,1])>.1


def test_low_side_camera_recovers_real_bay_size_on_reference_ground_plane():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    model=load_cameras(root/'config/parking_sensor_user_current.json')['left']
    plane=np.array([0.,0.,-.4])
    # Actual paint is rendered below the vehicle reference, not at sensor z=0.
    corners=np.array([[-.208,3.0],[-.208,8.0],[2.392,8.0],[2.392,3.0]])
    frame=np.full((480,640,3),80,np.uint8)
    for a,b in zip(corners,np.roll(corners,-1,axis=0)):
        direction=(b-a)/np.linalg.norm(b-a);normal=np.array([-direction[1],direction[0]])*.06
        pixels,valid=model.project([a+normal,b+normal,b-normal,a-normal],plane)
        assert valid.all()
        cv2.fillConvexPoly(frame,np.rint(pixels).astype(np.int32),(240,240,240))
    reference=GroundView(model,plane);_,mask=reference.warp(frame)
    candidates=marking_candidates(mask,valid_mask=reference.valid)
    complete=[c for c in candidates if c['extent_complete']]
    assert complete and complete[0]['width_m']==pytest.approx(2.6,abs=.2)
    assert complete[0]['depth_m']==pytest.approx(5.,abs=.3)
    # The old z=0 assumption compresses a complete bay into an undersized
    # rectangle, despite the image containing all of its actual paint.
    wrong=GroundView(model);_,wrong_mask=wrong.warp(frame)
    wrong_candidates=marking_candidates(wrong_mask,valid_mask=wrong.valid)
    assert wrong_candidates and all(c['width_m']<1.8 and c['depth_m']<3.5 for c in wrong_candidates)


@pytest.mark.parametrize('plane',[[float('nan'),0.,0.],[0.,0.,2.],[1.,0.,0.]])
def test_invalid_ground_reference_is_rejected(tmp_path,plane):
    p,_=config_file(tmp_path)
    with pytest.raises(ValueError):GroundView(load_cameras(p)['right'],plane)
