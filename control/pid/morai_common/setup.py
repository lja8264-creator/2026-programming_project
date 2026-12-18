from setuptools import find_packages,setup
setup(name='morai_common',version='0.1.0',packages=find_packages(),
      data_files=[('share/ament_index/resource_index/packages',['resource/morai_common']),('share/morai_common',['package.xml'])],
      install_requires=['setuptools'],zip_safe=True,maintainer='a',maintainer_email='a@todo.todo',license='Proprietary')
