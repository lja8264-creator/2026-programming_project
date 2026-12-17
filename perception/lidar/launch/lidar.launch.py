"""LiDAR perception, optional existing Velodyne driver, TF, and RViz."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node


def start(context):
    def value(name):return context.launch_configurations[name]
    def flag(name):return value(name).lower() in ('true','1','yes')
    share=Path(get_package_share_directory('morai_lidar_perception'))
    nodes=[]
    if flag('start_driver'):
        calibration=Path(get_package_share_directory('velodyne_pointcloud'))/'params/VLP16db.yaml'
        if flag('morai_bursts'):
            nodes.append(Node(package='morai_lidar_perception',executable='morai_burst_receiver',output='screen',
                              parameters=[{'device_ip':value('device_ip'),'port':int(value('port')),
                                           'frame_id':value('sensor_frame') }]))
        else:
            nodes.append(Node(package='velodyne_driver',executable='velodyne_driver_node',output='screen',
                       parameters=[{'device_ip':value('device_ip'),'port':int(value('port')),
                                    'model':'VLP16','rpm':600.,'frame_id':value('sensor_frame'),'gps_time':False,
                                    'cut_angle':float(value('cut_angle'))}]))
        nodes.append(Node(package='velodyne_pointcloud',executable='velodyne_transform_node',output='screen',
                       parameters=[{'calibration':str(calibration),'model':'VLP16','min_range':.9,
                                    'max_range':100.,'fixed_frame':'','target_frame':'','organize_cloud':True}],
                       remappings=[('/velodyne_points',value('input_topic'))]))
    if flag('publish_sensor_tf'):
        # MORAI sensor panel supplied by user: position metres, zero rotation.
        arguments=[]
        for key in ('x','y','z','roll','pitch','yaw'):arguments += ['--'+key,value('sensor_'+key)]
        arguments += ['--frame-id',value('target_frame'),'--child-frame-id',value('sensor_frame')]
        nodes.append(Node(package='tf2_ros',executable='static_transform_publisher',name='lidar_mount_tf',
                          arguments=arguments,output='screen'))
    nodes.append(Node(package='morai_lidar_perception',executable='lidar_obstacle_detector',
                      additional_env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
                      parameters=[str(share/'config/lidar.yaml'),
                                  {'input_topic':value('input_topic'),'target_frame':value('target_frame'),'x_max':float(value('x_max')),'x_min':float(value('x_min')),
                                   'deskew_enabled':flag('deskew_enabled')}],output='screen'))
    if flag('rviz'):
        nodes.append(Node(package='rviz2',executable='rviz2',name='lidar_obstacle_rviz',
                          arguments=['-d',str(share/'rviz/lidar_obstacles.rviz'),'-f',value('target_frame')],output='screen'))
    return nodes


def generate_launch_description():
    defaults={'x_min':'-35.0','x_max':'50.0','deskew_enabled':'true','start_driver':'false','publish_sensor_tf':'true','rviz':'true',
              'input_topic':'/velodyne_points','target_frame':'base_link','sensor_frame':'velodyne',
              'device_ip':'127.0.0.1','port':'2368','cut_angle':'-1.0','morai_bursts':'false','sensor_x':'1.07','sensor_y':'-0.01','sensor_z':'1.38',
              'sensor_roll':'0.0','sensor_pitch':'0.0','sensor_yaw':'0.0'}
    return LaunchDescription([DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()]+[OpaqueFunction(function=start)])
