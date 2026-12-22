cmake_minimum_required(VERSION 3.0.2)
project(ros_lab1_sim)
find_package(catkin REQUIRED)
catkin_package()
catkin_install_python(PROGRAMS scripts/mission_position.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
