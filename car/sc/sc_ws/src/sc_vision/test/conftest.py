"""pytest: import sc_vision from the package source tree (no colcon build needed)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
