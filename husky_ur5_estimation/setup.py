import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'husky_ur5_estimation'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='microsmart',
    maintainer_email='olalekanabdulmumeen3@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'base_sensor_sim = husky_ur5_estimation.base_sensor_sim:main',
            'base_estimator = husky_ur5_estimation.base_estimator_node:main',
            'base_logger = husky_ur5_estimation.base_logger:main',
            'warehouse_driver = husky_ur5_estimation.warehouse_driver:main',
            'pose_recorder = husky_ur5_estimation.pose_recorder:main',
            'station_arm_executor = husky_ur5_estimation.station_arm_executor:main',
            'arm_teach = husky_ur5_estimation.arm_teach:main',
            'arm_station_executor = husky_ur5_estimation.arm_station_executor:main',

        ],
    },
)