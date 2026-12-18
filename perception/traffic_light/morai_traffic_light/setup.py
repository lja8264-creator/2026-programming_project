from glob import glob
from setuptools import find_packages, setup
name = 'morai_traffic_light'
setup(name=name, version='0.1.0', packages=find_packages(exclude=['test']),
      data_files=[('share/ament_index/resource_index/packages', ['resource/'+name]),
                  ('share/'+name, ['package.xml']),
                  ('share/'+name+'/launch', glob('launch/*.launch.py')),
                  ('share/'+name+'/config', glob('config/*.yaml'))],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='a', maintainer_email='a@todo.todo',
      description='Six-class traffic-light inference and independent OpenCV viewer',
      license='Proprietary', entry_points={'console_scripts':[
          'traffic_light_detector = morai_traffic_light.detector_node:main',
          'traffic_light_viewer = morai_traffic_light.viewer_node:main']})
