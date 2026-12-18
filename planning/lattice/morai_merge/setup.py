from setuptools import find_packages, setup
setup(name='morai_merge', version='0.1.0', packages=find_packages(exclude=['test']),
      data_files=[('share/ament_index/resource_index/packages', ['resource/morai_merge']),
                  ('share/morai_merge', ['package.xml']),
                  ('share/morai_merge/config', ['config/merge_advisor.yaml']),
                  ('share/morai_merge/launch', ['launch/merge_advisor.launch.py'])],
      install_requires=['setuptools'], zip_safe=True, maintainer='a', maintainer_email='a@todo.todo',
      license='Proprietary', entry_points={'console_scripts':['merge_advisor = morai_merge.node:main',
                  'merge_coordinator = morai_merge.coordinator:main',
                  'road_speed_mode = morai_merge.road_speed_node:main',
                  'merge_path_executor = morai_merge.executor:main']})
