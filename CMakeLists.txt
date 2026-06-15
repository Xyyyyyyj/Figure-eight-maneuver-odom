cmake_minimum_required(VERSION 3.0.2)
project(scout_imu_odom)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  std_srvs
  geometry_msgs
  nav_msgs
  sensor_msgs
  tf2_ros
)

catkin_package()

execute_process(COMMAND chmod +x
  ${CMAKE_CURRENT_SOURCE_DIR}/scripts/imu_odom_node.py
  ${CMAKE_CURRENT_SOURCE_DIR}/scripts/imu_odom_node
)

catkin_install_python(PROGRAMS
  scripts/imu_odom_node.py
  scripts/imu_odom_node
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
