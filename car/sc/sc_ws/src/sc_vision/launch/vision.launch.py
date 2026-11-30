"""Patrol vision node (sc_vision.patrol_vision) in the vision venv.

  ros2 launch sc_vision vision.launch.py [use_sim_time:=true] [publish_light_state:=false]
      [out_root:=~/sc_vision_out] [out_dir:=none] [count_mode:=community|all]
      [vision_python:=<python of the vision venv>]   (default: $SC_VISION_PYTHON if set, else
       /home/community/smart-community/vision-env/bin/python)

The node needs torch / ultralytics / onnxruntime / rapidocr, which only the vision
venv has, so it is started as `<vision_python> -m sc_vision.patrol_vision` with the
environment of this launch (sourced ROS + workspace: PYTHONPATH finds sc_vision,
the ament index finds its models). Falls back to python3 (and then the console
script re-execs into $SC_VISION_PYTHON) when vision_python does not exist.
Include it from the patrol launch with IncludeLaunchDescription; it does not start
anything else.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration

VENV_PYTHON = '/home/community/smart-community/vision-env/bin/python'
ARGS = {
    # $SC_VISION_PYTHON (read by `ros2 run sc_vision patrol_vision` too) is the default, so one export serves both
    'vision_python': (os.environ.get('SC_VISION_PYTHON') or VENV_PYTHON, 'python with torch / ultralytics / rapidocr'),
    'use_sim_time': ('true', 'image stamps / TF on the simulation clock'),
    'publish_light_state': ('false', 'also publish /vision/light_state like sc_nav light_watch'),
    'out_root': ('~/sc_vision_out', 'runs go to <out_root>/<timestamp>/'),
    'out_dir': ('none', 'fixed run directory instead of out_root/<timestamp> (none = off)'),
    'count_mode': ('community', "summary head count: 'community' (residents) or 'all'"),
    'frames': ('3', 'frames fused per observe'),
    'ocr_threads': ('2', 'onnxruntime threads for the plate OCR'),
    'light_state_roi': ('0.5', 'top fraction of the image for /vision/light_state (= sc_nav light_watch roi)'),
}


def node(context):
    get = lambda k: LaunchConfiguration(k).perform(context)  # noqa: E731
    python = os.path.expanduser(get('vision_python'))
    actions = []
    if not os.path.exists(python):
        actions.append(LogInfo(msg='[sc_vision] %s not found, trying python3' % python))
        python = 'python3'
    params = []
    for k in ('use_sim_time', 'publish_light_state', 'out_root', 'out_dir', 'count_mode', 'frames', 'ocr_threads',
              'light_state_roi'):
        params += ['-p', '%s:=%s' % (k, get(k))]
    env = {'OMP_NUM_THREADS': '2', 'PYTHONUNBUFFERED': '1'}
    if python != 'python3':
        env['SC_VISION_PYTHON'] = python
    actions.append(ExecuteProcess(
        cmd=[python, '-m', 'sc_vision.patrol_vision', '--ros-args', '-r', '__node:=patrol_vision'] + params,
        name='patrol_vision', output='screen', additional_env=env, sigterm_timeout='20'))
    return actions


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v, description=d) for k, (v, d) in ARGS.items()]
        + [OpaqueFunction(function=node)])
