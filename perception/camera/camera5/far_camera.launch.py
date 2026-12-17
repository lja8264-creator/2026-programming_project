"""Read-only Camera-5 long-range profile."""
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,ExecuteProcess,OpaqueFunction,RegisterEventHandler,EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown


HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def start(context):
    values=context.launch_configurations
    camera=int(values['camera_id'])
    if camera!=5:raise ValueError('1번 카메라 차선 인식은 제거됐습니다. camera_id:=5를 사용하세요.')
    sensor=HERE/'config/camera5_sensor.json'
    roi=values['roi_config_file']or str(ROOT/f'config/camera{camera}_lane_far_roi.json')
    settings=dict(right_offset_m=values['right_offset_m'],show_window=values['show_window'],
        sensor_file=str(sensor),
        processing_width=values['processing_width'],auto_camera1_resolution='true',smooth_bev_masks='true',
        bev_near_m=values['near_m'],bev_far_m=values['far_m'],bev_width_m=values['width_m'],
        roi_enabled='false',roi_editor=values['roi_editor'],roi_config_file=roi)
    cmd=['/usr/bin/python3',str(HERE/'camera5_node.py'),'--ros-args']
    for name,value in settings.items():cmd.extend(['-p',f'{name}:={value}'])
    detector=ExecuteProcess(cmd=cmd,output='screen')
    nodes=[detector]
    if values['start_camera'].lower()in ('true','1','yes'):
        nodes.insert(0,ExecuteProcess(cmd=['/usr/bin/python3',str(HERE/'camera5_receiver.py'),'--ros-args',
            '-p',f'camera_port:={values["camera_port"]}','-p',f'shared_tap:={values["shared_tap"]}'],output='screen'))
    handlers=[RegisterEventHandler(OnProcessExit(target_action=node,
        on_exit=[EmitEvent(event=Shutdown(reason='Camera-5 far preview exited'))]))for node in nodes]
    return [*handlers,*nodes]


def generate_launch_description():
    # processing_width 1920 -> 1280 (2026-12-17): camera stays 1920x1080; only the lane detector's copy is
    # reduced. Tunnel frames: lane lines within ~1 cm of 1920, 122 -> 55 ms per frame.
    defaults=dict(camera_id='5',camera_port='9202',shared_tap='false',start_camera='true',near_m='.8',far_m='20.0',width_m='8.0',processing_width='1280',
        right_offset_m='0.10',show_window='true',roi_editor='false',roi_config_file='')
    return LaunchDescription([*[DeclareLaunchArgument(k,default_value=v)for k,v in defaults.items()],OpaqueFunction(function=start)])
