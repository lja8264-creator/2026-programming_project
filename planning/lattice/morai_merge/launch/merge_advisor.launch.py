from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    root=Path(get_package_share_directory('morai_merge'))
    map_path=Path(get_package_share_directory('morai_navigation'))/'maps'/'katri'
    return LaunchDescription([
        DeclareLaunchArgument('map_path',default_value=str(map_path)),
        Node(package='morai_merge',executable='merge_advisor',output='screen',
             parameters=[str(root/'config'/'merge_advisor.yaml'),{'map_path':LaunchConfiguration('map_path')}])])
