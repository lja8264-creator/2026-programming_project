from pathlib import Path
from setuptools import find_packages, setup
name = 'morai_bringup'
data = [('share/ament_index/resource_index/packages', ['resource/morai_bringup']), ('share/morai_bringup', ['package.xml'])]
for folder in ['launch', 'config', 'rviz']:
    for path in Path(folder).rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix not in ('.pyc','.pyo'):
            data.append(('share/' + name + '/' + str(path.parent), [str(path)]))
setup(name=name, version='0.1.0', packages=find_packages(exclude=['test']),
      data_files=data, install_requires=['setuptools'], zip_safe=True,
      maintainer='a', maintainer_email='a@todo.todo',
      description='Migrated MORAI ROS 2 components', license='Proprietary',
      entry_points={'console_scripts': []})
