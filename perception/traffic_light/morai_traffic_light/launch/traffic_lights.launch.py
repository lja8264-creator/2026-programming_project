"""Camera receiver + headless traffic detector + optional OpenCV viewer."""
import sys
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config = str(Path(get_package_share_directory('morai_traffic_light')) / 'config/traffic_light.yaml')
    def value(name):
        return LaunchConfiguration(name)
    camera = Node(package='morai_camera', executable='camera_receiver',
        condition=IfCondition(value('start_camera')),
        parameters=[{'camera_port': ParameterValue(value('camera_port'), value_type=int),
                     'show_window': ParameterValue(value('camera_window'), value_type=bool)}], output='screen')
    detector = Node(package='morai_traffic_light', executable='traffic_light_detector',
        prefix=value('inference_python'), remappings=[('/camera/image_raw', value('image_topic'))], parameters=[config, {
            'weights': value('weights'),
            'confidence': ParameterValue(value('confidence'), value_type=float),
            'device': ParameterValue(value('device'), value_type=str),
            'image_size': ParameterValue(value('image_size'), value_type=int)}], output='screen')
    viewer = Node(package='morai_traffic_light', executable='traffic_light_viewer',
        condition=IfCondition(value('show_window')), parameters=[config], output='screen')
    args = dict(weights='', inference_python=sys.executable, start_camera='true',
                image_topic='/camera/image_raw', camera_port='9092', camera_window='false', show_window='true',
                confidence='0.35', device='0', image_size='640')
    handlers = [RegisterEventHandler(OnProcessExit(target_action=node,
        on_exit=[EmitEvent(event=Shutdown(reason=f'{name} exited'))]))
        for node, name in [(camera, 'camera receiver'), (detector, 'traffic detector')]]
    return LaunchDescription([*[DeclareLaunchArgument(k, default_value=v) for k, v in args.items()],
                              *handlers, camera, detector, viewer])
