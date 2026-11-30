"""Run this package's ROS nodes with the interpreter of ~/sc_finals_venv.

tools/car_setup.sh installs the recognition dependencies (numpy, OpenCV with SIFT,
onnxruntime, rapidocr, ...) into that venv (--system-site-packages, so rospy and the
ROS message packages stay importable). rosrun / roslaunch start a node with the system
python3; reexec() replaces the process (same pid, so roslaunch keeps managing it) with
the venv interpreter running the same script and arguments. $SC_FINALS_VENV changes the
path; without the venv the node goes on with the current interpreter. Call it before
importing numpy / cv2.
"""
import os
import sys


def reexec():
    venv = os.path.expanduser(os.environ.get('SC_FINALS_VENV', '~/sc_finals_venv'))
    python = os.path.join(venv, 'bin', 'python')
    if os.path.isfile(python) and os.path.realpath(sys.prefix) != os.path.realpath(venv) \
            and not os.environ.get('SC_FINALS_REEXEC'):
        os.environ['SC_FINALS_REEXEC'] = '1'
        os.execv(python, [python] + sys.argv)
