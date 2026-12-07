#!/bin/bash
# Auto-detect LEAP Hand USB port and launch

source ~/leap_ws/devel/setup.bash

# Try to find the LEAP Hand USB device
if [ -e /dev/ttyUSB0 ]; then
    PORT=/dev/ttyUSB0
elif [ -e /dev/ttyUSB1 ]; then
    PORT=/dev/ttyUSB1
elif [ -e /dev/ttyUSB2 ]; then
    PORT=/dev/ttyUSB2
elif [ -e /dev/ttyUSB3 ]; then
    PORT=/dev/ttyUSB3
elif [ -e /dev/ttyUSB4 ]; then
    PORT=/dev/ttyUSB4
elif [ -e /dev/ttyUSB5 ]; then
    PORT=/dev/ttyUSB5
elif [ -e /dev/ttyUSB6 ]; then
    PORT=/dev/ttyUSB6
else
    echo "ERROR: No /dev/ttyUSB* device found. Is the LEAP Hand connected?"
    exit 1
fi

echo "Found LEAP Hand on $PORT"
roslaunch leap_hand leap.launch urdf_file:=leap_right.urdf port:=$PORT
