#!/bin/bash
if ! ls /dev/ttyUSB* >/dev/null 2>&1; then
  echo "No /dev/ttyUSB* - reloading FTDI driver..."
  sudo modprobe -r ftdi_sio; sudo modprobe ftdi_sio; sleep 2
fi
ls /dev/ttyUSB* || { echo "ERROR: hand USB not found. Replug USB / check power."; exit 1; }
cd ~/catkin_ws && source test_env/bin/activate
source /opt/ros/noetic/setup.bash && source devel/setup.bash
cd src/ros_module && roslaunch example.launch
