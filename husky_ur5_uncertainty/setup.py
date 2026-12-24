import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'husky_ur5_uncertainty'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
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
            'supervisor_node = husky_ur5_uncertainty.supervisor_node:main',
            'sync_gate_node = husky_ur5_uncertainty.sync_gate_node:main',
            'ee_uncertainty_node = husky_ur5_uncertainty.ee_uncertainty_node:main',
        ],
    },
)
