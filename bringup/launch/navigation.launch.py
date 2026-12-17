"""MGeo navigation + optional independent camera processing; preview by default."""
from pathlib import Path
import json
import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, LogInfo, ExecuteProcess
from launch_ros.actions import Node
from morai_navigation.lane_change_transition import transition_length


def start(context):
    def value(name):return context.launch_configurations[name]
    def boolean(name):return value(name).lower() in ('true','1','yes')
    nav=Path(get_package_share_directory('morai_navigation'))
    config=Path(get_package_share_directory('morai_bringup'))/'config/vehicle.yaml'
    configuration=yaml.safe_load(config.read_text())
    vehicle_geometry=configuration['path_tracker']['ros__parameters']
    geometry={k:float(vehicle_geometry[k]) for k in ('wheelbase','max_steer_deg','steering_command_limit','front','rear','half_width')}
    geometry['continuous_polygon_sweep']=configuration['vehicle_command_bridge']['ros__parameters'].get('continuous_polygon_sweep',True)
    geometry['fixed_cruise_speed']=boolean('fixed_speed')
    follow_requested=context.launch_configurations.get('follow_lattice_route','false').lower() in ('true','1','yes')
    guard_policy={k:float(configuration['vehicle_command_bridge']['ros__parameters'][k]) for k in
                  ('safety_reaction_s','safety_deceleration_mps2','safety_clearance_m')}
    if follow_requested:
        follow_guard=yaml.safe_load(config.with_name('lattice_follow.yaml').read_text()).get('vehicle_command_bridge',{}).get('ros__parameters',{})
        guard_policy.update({k:float(follow_guard[k]) for k in guard_policy if k in follow_guard})
    follower_profile=dict(vehicle_geometry)
    follower_profile.update(yaml.safe_load(config.with_name('lattice_follow.yaml').read_text()).get('path_tracker',{}).get('ros__parameters',{}))
    pursuit_policy={**{'guard_pursuit_'+k:follower_profile.get(k,v)for k,v in [('lookahead_base_m',2.),('lookahead_time_s',.8),('maximum_lookahead_m',30.),('minimum_lookahead_time_s',0.),('control_prediction_s',0.)]},'guard_pursuit_curvature_lookahead':follower_profile.get('curvature_lookahead',False),
                    'guard_pursuit_turn_preview_angle':follower_profile.get('turn_preview_angle',.5),
                    'guard_pursuit_minimum_lookahead_m':follower_profile.get('minimum_lookahead_m',1.2),
                    'guard_pursuit_steering_rate_per_second':follower_profile.get('steering_rate_per_second',.7),
                    'guard_pursuit_acceleration_mps2':2. if boolean('fixed_speed') else 1.}
    map_path=value('map_path') or str(nav/'maps/katri')
    frame='mgeo_local'
    # Keep the inspection/legacy fixed profile at 30. Explicit Stage2 follow
    # uses the requested cruise, including the user's new 50 km/h profile.
    speed=30. if boolean('fixed_speed') and not follow_requested else float(value('max_speed_kmh'));drive=boolean('drive_enabled')
    inspection=boolean('inspection_only')
    follow_local=context.launch_configurations.get('follow_lattice_route','false').lower() in ('true','1','yes')
    if inspection and follow_local:raise ValueError('Route execution requires inspection_only:=false')
    if inspection and (drive or boolean('auto_start')):
        raise ValueError('Stage 1 is manual inspection only: drive_enabled and auto_start must be false')
    merge_enabled=boolean('merge_enabled') and follow_local
    replay = context.launch_configurations.get('sim_accident_replay', 'false').lower() in ('true', '1', 'yes')
    if replay and not (merge_enabled and boolean('merge_simulator_objects') and drive
                       and boolean('lattice_enabled') and not inspection and not boolean('parking_control')
                       and not boolean('auto_start') and int(value('command_port')) == 9093
                       and configuration['vehicle_command_bridge']['ros__parameters']['sim_ip'] == '127.0.0.1'):
        raise ValueError('Accident replay requires local MORAI Lattice with manual start and simulator objects')
    replay_commands = [('/vehicle/control_cmd', '/morai_sim/accident_replay/control_cmd')] if replay else []
    highway_enabled=boolean('speed_sign_highway_enabled') and follow_local and not inspection
    road_policy={'speed_sign_highway_enabled':highway_enabled}
    obstacle_policy={'obstacle_age_stop_enabled':context.launch_configurations.get('obstacle_age_stop_enabled','true').lower() in ('true','1','yes')}
    recover=context.launch_configurations.get('auto_safety_recovery','false').lower() in ('true','1','yes')
    if recover and not (follow_local and drive and boolean('lattice_enabled') and not inspection):
        raise ValueError('Conditional safety recovery requires lattice simulation driving')
    parking_control=boolean('parking_control')
    traffic_fsm=boolean('traffic_light_fsm') and (follow_local or parking_control)
    # The explicit MORAI braking switch covers downstream obstacle speed
    # governors as well as the bridge; otherwise they still demand a stop.
    executor_braking=({} if boolean('emergency_braking_enabled') else
        {'nominal_guard_enabled':False,'moving_guard_profile_enabled':False,'nominal_cap_carry_enabled':False})
    planner_braking={} if boolean('emergency_braking_enabled') else {'guard_preview_enabled':False}
    common={'frame_id':frame,'max_speed_kmh':speed,'drive_enabled':drive,'auto_safety_recovery':recover,**road_policy,**obstacle_policy}
    nodes=[LogInfo(msg='Stage 1: MANUAL DRIVING; no tracker or UDP command bridge' if inspection else f'Effective driving profile: {speed:.1f}km/h, fixed_speed={boolean("fixed_speed")}, drive_enabled={drive}'),
        Node(package='morai_vehicle_interface',executable='vehicle_state_publisher',
             parameters=[str(config),{'frame_id':frame,'status_port':int(value('status_port')),
                                      'pose_source':'gnss' if boolean('gnss_localization') else 'truth'}],output='screen'),
        Node(package='morai_vehicle_interface',executable='vehicle_state_subscriber',output='screen'),
        Node(package='morai_navigation',executable='map_publisher',
             parameters=[{'map_path':map_path,'frame_id':frame}],output='screen'),
    ]
    if boolean('gnss_localization'):
        # MORAI GPS/IMU UDP -> pose; GPS is ignored inside GNSS-denied zones (tunnel) and dead-reckoned.
        zones=Path(get_package_share_directory('morai_bringup'))/'config/gnss_denied_zones.json'
        nodes.append(Node(package='morai_vehicle_interface',executable='gnss_localizer',
            parameters=[{'frame_id':frame,'denied_zones_file':str(zones) if zones.is_file() else '',
                         'gnss_position_gain':0.3,'position_snap_m':1.0,'heading_latency_s':0.055}],output='screen'))
    if highway_enabled:
        nodes.append(Node(package='morai_merge',executable='road_speed_mode',
            parameters=[{'normal_cruise_kmh':speed,'sign_port':int(value('speed_sign_port'))}],output='screen'))
    # Manual inspection previews the destination without vehicle controllers.
    # Explicit follow mode executes the global-referenced lattice local plan.
    nodes.append(Node(package='morai_navigation',executable='global_planner',
             parameters=[*([str(config.with_name('lattice_follow.yaml'))] if follow_local else []),geometry,{'map_path':map_path,'frame_id':frame,'append_goals':boolean('append_goals'),'allow_lane_changes':boolean('allow_lane_changes'),
                          # Planner allows up to 6m lane separation. Size its
                          # global lane-change edges for cruise as well, rather
                          # than forcing 50km/h through a legacy 20m connector.
                          'lane_change_length':max(20.,transition_length(speed/3.6,6.)) if follow_local else 20.,
                          'save_path':value('save_path') or str(Path.home()/'.ros/morai_navigation/last_plan.json')}],output='screen'))
    # GNSS mode: tunnel_lane_mux sits between path_tracker and the bridge and steers by
    # Camera-5 lanes inside GNSS-denied zones (tunnel); elsewhere it passes commands through.
    tunnel_mux = boolean('gnss_localization') and not replay and not inspection and not parking_control
    tunnel_commands = [('/vehicle/control_cmd', '/vehicle/control_cmd_nav')] if tunnel_mux else []
    if tunnel_mux:
        workspace = Path(get_package_share_directory('morai_bringup')).parents[3]
        zones_file = Path(get_package_share_directory('morai_bringup'))/'config/gnss_denied_zones.json'
        nodes.append(ExecuteProcess(cmd=['/usr/bin/python3', str(workspace/'experiments/camera1_center_follow/tunnel_lane_mux.py'),
            '--ros-args', '-p', f'denied_zones_file:={zones_file}', '-p', 'tunnel_speed_kmh:=50.0'], output='screen'))
        # Parking mode supervisor, PREVIEW stage: parking-sign confirmation + LiDAR bay occupancy, no commands.
        sign_cfg = Path(get_package_share_directory('morai_bringup'))/'config/parking_sign.json'
        sign_args = []
        if sign_cfg.is_file():
            sign_args = ['--sign-xy', *[str(v) for v in json.loads(sign_cfg.read_text())['xy']]]
        # parking_user_confirm:=true -> the supervisor waits for the parking GUI's choice instead of parking by itself.
        if boolean('parking_user_confirm'): sign_args.append('--require-confirm')
        # parking_lap:=true -> after the parking sign, one lap of the lot's ring aisle while searching for a bay.
        if boolean('parking_lap'): sign_args.append('--lap')
        # parking_auto_entrance:=true -> on the parking sign, the lot entrance node is added at once (also while driving).
        if boolean('parking_auto_entrance'): sign_args.append('--auto-entrance')
        nodes.append(ExecuteProcess(cmd=['/usr/bin/python3', str(workspace/'rear_parking/tools/parking_supervisor.py'), *sign_args], output='screen'))
        if boolean('parking_user_confirm'):
            nodes.append(ExecuteProcess(cmd=['/usr/bin/python3', str(workspace/'rear_parking/tools/parking_gui.py')], output='screen'))
    if not inspection and not parking_control:
        nodes += [Node(package='morai_vehicle_interface',executable='vehicle_command_bridge',
             parameters=[str(config),*([str(config.with_name('lattice_follow.yaml'))] if follow_local else []),common,geometry,guard_policy,{'traffic_light_fsm_enabled':traffic_fsm,'safety_latch_restore_path':value('safety_latch_restore_path'),'safety_latch_enabled':boolean('safety_latch_enabled'),'hold_steering_on_stop':follow_local,'command_port':int(value('command_port')),'safety_enabled':boolean('lattice_enabled') and boolean('emergency_braking_enabled')}],remappings=([('/perception/planning_obstacles','/safety/current_obstacles')] if follow_local else []) + replay_commands,output='screen'),
        Node(package='morai_navigation',executable='path_tracker',
             remappings=replay_commands + tunnel_commands + ([('/planning/local_plan', '/morai_sim/accident_replay/local_plan')] if replay else []),
             parameters=[str(config),*([str(config.with_name('lattice_follow.yaml'))] if follow_local else []),common,geometry,{'traffic_light_fsm_enabled':traffic_fsm,'hold_steering_on_stop':follow_local,'safety_enabled':boolean('lattice_enabled') and boolean('emergency_braking_enabled'),'fixed_speed':boolean('fixed_speed'),'lattice_enabled':boolean('lattice_enabled'),'auto_start':boolean('auto_start'),'corner_speed_kmh':min(speed,float(value('corner_speed_kmh')))}],output='screen'),
        Node(package='morai_navigation',executable='route_rviz',
             parameters=[{'frame_id':frame,'recorded_route':value('recorded_route')}],output='screen'),
        ]
    if follow_local:
        if merge_enabled:
            merge_share=Path(get_package_share_directory('morai_merge'))
            # The executor stops while the coordinator is unavailable and
            # validates a fresh plan before permitting motion again.
            nodes.append(Node(package='morai_merge',executable='merge_coordinator',output='both',
                respawn=True,respawn_delay=1.0,respawn_max_retries=3,
                parameters=[str(merge_share/'config/merge_advisor.yaml'),geometry,guard_policy,
                    {**road_policy,**obstacle_policy,'map_path':map_path,'frame_id':frame,'max_speed_kmh':speed,
                     'allow_lane_changes':boolean('allow_lane_changes'),
                     'sim_accident_replay':replay, 'simulator_objects_enabled':boolean('merge_simulator_objects')}],
                additional_env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}))
        nodes.append(Node(package='morai_navigation',executable='execution_obstacle_bridge',parameters=[{**obstacle_policy,'frame_id':frame,'immediate_scan_updates':True}],additional_env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},output='screen'))
        nodes.append(Node(package='morai_merge'if merge_enabled else 'morai_navigation',
            executable='merge_path_executor'if merge_enabled else 'local_path_executor',
            parameters=[str(config.with_name('lattice_follow.yaml')),geometry,guard_policy,{**road_policy,**obstacle_policy,'map_path':map_path,'frame_id':frame,'max_speed_kmh':speed,'allow_lane_changes':boolean('allow_lane_changes')},executor_braking],
            remappings=([('/safety/current_obstacles','/merge_advisor/execution_obstacles')] if merge_enabled else [])
                       + ([('/planning/local_path','/morai_sim/accident_replay/native_local_path')] if replay else []),
            additional_env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},output='screen'))
    if inspection or follow_local:
        nodes.append(Node(package='morai_navigation',executable='lattice_route_planner' if follow_local else 'lattice_inspector',
            remappings=[('/planning/local_plan','/planning/lattice_plan_candidate' if merge_enabled else '/planning/local_plan_candidate'),('/planning/local_path','/planning/proposed_local_path')] if follow_local else [],
            additional_env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
            parameters=[str(config.with_name('lattice_stage1.yaml')),*([str(config.with_name('lattice_follow.yaml'))] if follow_local else []),geometry,*([guard_policy,pursuit_policy,planner_braking] if follow_local else []),
                {'avoidance_global_replan_enabled':merge_enabled},
                {**road_policy,**obstacle_policy,'map_path':map_path,'frame_id':frame,'candidate_count':int(value('candidate_count')),
                 'candidate_spacing_m':float(value('candidate_spacing_m')),
                 'minimum_horizon_m':float(value('minimum_horizon_m')),
                 'maximum_horizon_m':float(value('maximum_horizon_m')),
                 'horizon_time_s':float(value('horizon_time_s')),**({'max_speed_kmh':speed,
                    'global_curve_seed_path':value('global_curve_seed_path')} if follow_local else {})}],output='screen'))
    elif boolean('lattice_enabled'):
        nodes.append(Node(package='morai_navigation',executable='lattice_planner',
                          additional_env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
                          parameters=[geometry,{'require_tracked_obstacles':True,'map_path':map_path,'frame_id':frame,'max_speed_kmh':speed,'fixed_speed':boolean('fixed_speed'),'lane_behavior_enabled':boolean('lane_behavior_enabled'),'lane_change_min_gain_s':float(value('lane_change_min_gain_s')),'lane_change_cost_s':float(value('lane_change_cost_s')),'return_to_global_enabled':boolean('return_to_global_enabled'),'return_to_global_clear_s':float(value('return_to_global_clear_s')),'allow_lane_changes':boolean('allow_lane_changes')}],output='screen'))
    if traffic_fsm:
        nodes.append(Node(package='morai_navigation',executable='traffic_light_fsm',
            parameters=[str(config.with_name('traffic_fsm.yaml')),*([str(config.with_name('lattice_follow.yaml'))] if follow_local else []),
                {**road_policy,**obstacle_policy,'frame_id':frame,'map_path':map_path,'max_speed_kmh':speed,'front_m':geometry['front'],'rear':geometry['rear'],
                 'signal_source':value('traffic_signal_source'),
                 'simulator_three_lamp_left_on_green':boolean('simulator_three_lamp_left_on_green')}],
            additional_env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},output='screen'))
    if boolean('camera'):
        # Keep raw images available to other camera consumers.
        # Camera-1 lane recognition has been retired.
        nodes.append(Node(package='morai_camera',executable='camera_receiver',
                          parameters=[{'camera_port':int(value('camera_port'))}],output='screen'))
    if boolean('rviz'):
        rviz=Path(get_package_share_directory('morai_bringup'))/'rviz/map_obstacles_3d.rviz' if inspection else nav/'rviz/navigation.rviz'
        nodes.append(Node(package='rviz2',executable='rviz2',arguments=['-d',str(rviz)],output='screen'))
    return nodes


def generate_launch_description():
    defaults={'obstacle_age_stop_enabled':'true','parking_control':'false','return_to_global_enabled':'true','return_to_global_clear_s':'0.0','lane_behavior_enabled':'true','lane_change_min_gain_s':'2.0','lane_change_cost_s':'2.0','fixed_speed':'false','lattice_enabled':'false','drive_enabled':'false','auto_start':'false','max_speed_kmh':'30.0','corner_speed_kmh':'30.0',
              'rviz':'true','camera':'true','lane_window':'false','traffic_signal_source':'camera','simulator_three_lamp_left_on_green':'false','traffic_light_fsm':'false',
              'allow_lane_changes':'true','append_goals':'true','map_path':'','status_port':'9094','camera_port':'9092','command_port':'9093','recorded_route':'','save_path':'',
              'global_curve_seed_path':'~/.ros/morai_navigation/global_curve_seed.json',
              'speed_sign_highway_enabled':'false','speed_sign_port':'9211',
              'merge_enabled':'false','merge_simulator_objects':'false','sim_accident_replay':'false','emergency_braking_enabled':'true','safety_latch_enabled':'false','safety_latch_restore_path':'','auto_safety_recovery':'false','follow_lattice_route':'false','inspection_only':'false','candidate_count':'7','candidate_spacing_m':'1.3','minimum_horizon_m':'35.0','maximum_horizon_m':'35.0','horizon_time_s':'3.0','gnss_localization':'false','parking_user_confirm':'true','parking_lap':'true','parking_auto_entrance':'true'}
    return LaunchDescription([DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()]+[OpaqueFunction(function=start)])
