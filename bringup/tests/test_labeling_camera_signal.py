import importlib.util
from pathlib import Path
import json
import time
import pytest
from dataclasses import replace
from std_msgs.msg import String
from test_traffic_fsm_node import fsm_node, red_message

path=Path(__file__).resolve().parents[1]/'external/MORAI_LABELING_FINAL/traffic_output.py'
spec=importlib.util.spec_from_file_location('labeling_traffic_output',path)
output=importlib.util.module_from_spec(spec);spec.loader.exec_module(output)


@pytest.mark.parametrize('resolution',[(640,480),(1920,1080)])
def test_camera5_payload_reaches_camera_fsm_without_simulator_socket(fsm_node,resolution):
    n=fsm_node;n.camera_frame='camera5_link'
    n.camera=replace(n.camera,width=resolution[0],height=resolution[1])
    assert n.signal_source=='camera' and n.traffic_socket is None
    source=red_message(n);d=source['detections'][0]
    source['width'],source['height']=resolution
    stamp=source['stamp']['sec']+source['stamp']['nanosec']/1e9
    kept=[dict(source='traffic',class_id=d['class_id'],class_name=d['name'],confidence=d['confidence'],box=d['xyxy']),
          dict(source='sign',class_name='110',confidence=.9,box=[1,1,20,20])]
    value=output.payload(kept,stamp,source['width'],source['height'])
    assert len(value['detections'])==1
    n.on_detections(String(data=json.dumps(value)));n.tick()
    result=json.loads(n.output.msg.data)
    assert result['state']=='APPROACH_RED'
    assert result['association']['matches'][0]['signal_id']=='ours'


def test_empty_camera_frame_is_published_without_inventing_green():
    value=output.payload([],time.time(),640,480)
    assert value['detections']==[] and value['frame_id']=='camera5_link'


def test_stale_camera_inference_is_not_published():
    sink=output.TrafficOutput.__new__(output.TrafficOutput)
    sink.publish([],time.time()-1.,640,480)  # No publisher access for stale frames.
