"""3D MGeo map + ego + global obstacle boxes; no raw pointcloud displays."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, GroupAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration,PythonExpression
from launch.conditions import IfCondition
from launch_ros.actions import Node


def generate_launch_description():
    share=Path(get_package_share_directory('morai_bringup'))
    lidar=Path(get_package_share_directory('morai_lidar_perception'))
    return LaunchDescription([
        DeclareLaunchArgument('start_driver',default_value='true'),
        DeclareLaunchArgument('save_path',default_value=''),
        DeclareLaunchArgument('sim_accident_replay',default_value='false'),
        DeclareLaunchArgument('merge_enabled',default_value='false'),
        DeclareLaunchArgument('merge_simulator_objects',default_value='false'),
        DeclareLaunchArgument('speed_sign_highway_enabled',default_value='false'),
        DeclareLaunchArgument('parking_user_confirm',default_value='true'),
        DeclareLaunchArgument('parking_lap',default_value='true'),
        DeclareLaunchArgument('parking_auto_entrance',default_value='true'),
        DeclareLaunchArgument('speed_sign_port',default_value='9211'),
        DeclareLaunchArgument('lidar_x_min',default_value=PythonExpression([
            "'-100.0' if '",LaunchConfiguration('merge_enabled'),"' in ('true','1','yes') else '-35.0'"])),
        DeclareLaunchArgument('lidar_x_max',default_value='50.0'),
        DeclareLaunchArgument('lidar_cut_angle',default_value='-1.0'),
        DeclareLaunchArgument('morai_lidar_bursts',default_value='false'),
        DeclareLaunchArgument('lidar_sensor_x',default_value='1.07'),
        DeclareLaunchArgument('lidar_sensor_y',default_value='-0.01'),
        DeclareLaunchArgument('lidar_sensor_z',default_value='1.38'),
        *[DeclareLaunchArgument(k,default_value=v) for k,v in {
            'obstacle_age_stop_enabled':'true','parking_control':'false','traffic_signal_source':'camera','simulator_three_lamp_left_on_green':'false','traffic_light_fsm':'false','return_to_global_enabled':'true','return_to_global_clear_s':'0.0','lane_behavior_enabled':'true','lane_change_min_gain_s':'2.0','lane_change_cost_s':'2.0','fixed_speed':'true','lattice_enabled':'true','drive_enabled':'false','auto_start':'false','max_speed_kmh':'30.0',
            'corner_speed_kmh':'30.0','allow_lane_changes':'true','append_goals':'true',
            'map_path':'','status_port':'9094','command_port':'9093','rviz':'true',
            'global_curve_seed_path':'~/.ros/morai_navigation/global_curve_seed.json',
            'emergency_braking_enabled':'true','safety_latch_enabled':'false','safety_latch_restore_path':'','auto_safety_recovery':'false','follow_lattice_route':'false','inspection_only':'true','candidate_count':'7','candidate_spacing_m':'1.3','minimum_horizon_m':'35.0','maximum_horizon_m':'35.0','horizon_time_s':'3.0','gnss_localization':'false'}.items()],
        GroupAction([IncludeLaunchDescription(PythonLaunchDescriptionSource(str(share/'launch/navigation.launch.py')),
                                 launch_arguments={**{'camera':'false','rviz':'false'},
                                                   **{k:LaunchConfiguration(k) for k in ('obstacle_age_stop_enabled','speed_sign_highway_enabled','speed_sign_port','merge_enabled','merge_simulator_objects','sim_accident_replay','parking_control','traffic_signal_source','simulator_three_lamp_left_on_green','emergency_braking_enabled','safety_latch_enabled','traffic_light_fsm','global_curve_seed_path','safety_latch_restore_path','auto_safety_recovery','follow_lattice_route','inspection_only','candidate_count','candidate_spacing_m','minimum_horizon_m','maximum_horizon_m','horizon_time_s','return_to_global_enabled','return_to_global_clear_s','lane_behavior_enabled','lane_change_min_gain_s','lane_change_cost_s','fixed_speed','lattice_enabled','drive_enabled','auto_start','max_speed_kmh','corner_speed_kmh','allow_lane_changes','append_goals','map_path','status_port','command_port','save_path','gnss_localization','parking_user_confirm','parking_lap','parking_auto_entrance')}}.items())],scoped=True),
        GroupAction([IncludeLaunchDescription(PythonLaunchDescriptionSource(str(lidar/'launch/lidar.launch.py')),
                                 launch_arguments={'rviz':'false','start_driver':LaunchConfiguration('start_driver'),
                                                   'cut_angle':LaunchConfiguration('lidar_cut_angle'),
                                                   'morai_bursts':LaunchConfiguration('morai_lidar_bursts'),
                                                   **{'sensor_'+axis:LaunchConfiguration('lidar_sensor_'+axis) for axis in ('x','y','z')},
                                                   'x_max':LaunchConfiguration('lidar_x_max'),
                                                   'x_min':LaunchConfiguration('lidar_x_min')}.items())],scoped=True),
        Node(package='morai_lidar_perception',executable='map_obstacle_view',
             additional_env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
             parameters=[str(lidar/'config/lidar.yaml'),{'map_path':LaunchConfiguration('map_path')}],output='screen'),
        Node(package='rviz2',executable='rviz2',name='map_obstacle_rviz',condition=IfCondition(LaunchConfiguration('rviz')),
             arguments=['-d',str(share/'rviz/map_obstacles_3d.rviz')],output='screen'),
        Node(package='morai_lidar_perception',executable='obstacle_display',
             additional_env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}, output='screen'),
    ])
