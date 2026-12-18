from pathlib import Path
from setuptools import find_packages, setup
name='morai_lidar_perception'
data=[('share/ament_index/resource_index/packages',['resource/'+name]),('share/'+name,['package.xml'])]
for folder in ('launch','config','rviz'):
    for p in Path(folder).rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pyo'):
            data.append(('share/'+name+'/'+str(p.parent),[str(p)]))
setup(name=name,version='0.1.0',packages=find_packages(exclude=['test']),data_files=data,
      install_requires=['setuptools'],zip_safe=True,maintainer='a',maintainer_email='a@todo.todo',
      description='MORAI LiDAR geometric obstacle detection',license='Proprietary',
      entry_points={'console_scripts':['lidar_obstacle_detector = morai_lidar_perception.lidar_obstacle_detector:main',
                                      'map_obstacle_view = morai_lidar_perception.map_obstacle_view:main',
                                      'obstacle_display = morai_lidar_perception.obstacle_display:main',
                                      'morai_burst_receiver = morai_lidar_perception.morai_burst_receiver:main']})
