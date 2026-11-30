cmake_minimum_required(VERSION 3.0.2)
project(sc_finals)
find_package(catkin REQUIRED)
catkin_python_setup()
catkin_package()
catkin_install_python(PROGRAMS scripts/finals_node scripts/record_points.py scripts/fake_nav.py scripts/finals_start.py
  scripts/cmd_guard.py scripts/race_start.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch config data DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
