from setuptools import setup

package_name = 'drone_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='your-email@example.com',
    description='PX4 drone control package for marker detection and bombing',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'go_to_marker = drone_control.go_to_marker:main',
            'detect_and_drop = drone_control.detect_and_drop:main',
        ],
    },
)
