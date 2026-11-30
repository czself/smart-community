"""Console script `ros2 run sc_vision patrol_vision`.

colcon gives console scripts the system python3, which has no torch / ultralytics /
onnxruntime. Before importing anything heavy, hand over to the vision venv
($SC_VISION_PYTHON, default /home/community/smart-community/vision-env/bin/python)
running `-m sc_vision.patrol_vision` with the same arguments and environment.
"""
import importlib.util
import os
import sys

VENV_PYTHON = '/home/community/smart-community/vision-env/bin/python'


def main():
    if importlib.util.find_spec('torch') is None:
        venv = os.path.expanduser(os.environ.get('SC_VISION_PYTHON', VENV_PYTHON))
        # (a venv python is a symlink to the system interpreter, so compare by a guard variable)
        if os.path.exists(venv) and not os.environ.get('SC_VISION_REEXEC'):
            os.environ['SC_VISION_REEXEC'] = '1'
            os.execv(venv, [venv, '-m', 'sc_vision.patrol_vision'] + sys.argv[1:])
        print('sc_vision: no torch in %s (vision venv %s %s; set SC_VISION_PYTHON)'
              % (sys.executable, venv, 'has no torch either' if os.path.exists(venv) else 'not found'), file=sys.stderr)
    from sc_vision.patrol_vision import main as node_main
    node_main()
