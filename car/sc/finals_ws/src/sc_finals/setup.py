from distutils.core import setup

from catkin_pkg.python_setup import generate_distutils_setup

setup(**generate_distutils_setup(packages=['sc_finals', 'sc_finals.vision', 'sc_finals.backends'],
                                 package_dir={'': 'src'}))
