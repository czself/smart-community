from glob import glob

from setuptools import find_packages, setup

package_name = 'sc_vision'
share = 'share/' + package_name

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test', 'tools']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        (share, ['package.xml']),
        (share + '/launch', glob('launch/*.py')),
        (share + '/models', glob('models/*.pt') + glob('models/*.json')),
        (share + '/models/ocr', glob('models/ocr/*.onnx')),
        (share + '/templates', glob('templates/*.png')),
        (share + '/fonts', glob('fonts/*')),
        (share + '/licenses', glob('licenses/*')),
        (share + '/tools', glob('tools/*.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Shenlin',
    maintainer_email='team@example.com',
    description='Patrol vision node (people / plates / traffic lights) for the smart community',
    license='AGPL-3.0-only',
    entry_points={
        'console_scripts': [
            # system python3 shebang (no torch): the launcher re-execs into the vision venv
            'patrol_vision = sc_vision.launcher:main',
        ],
    },
)
