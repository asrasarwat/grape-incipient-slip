#!/usr/bin/env python3
"""Hold the two-finger grape pinch pose for camera alignment.
Commands:  p = pinch   o = open   q = quit (opens hand)"""
import threading, rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

TOPIC = "/leaphand_node/cmd_allegro"
NAMES = [f"joint_{i}" for i in range(16)]
OPEN  = [0.0] * 16
PINCH = [ 0.057,  1.800,  0.059, -0.268,   # index
          -0.028, -0.005, -0.004, -0.000,   # middle
          -0.028,  0.047, -0.086,  0.041,   # ring
           1.533,  0.041,  0.434, -0.426]   # thumb  (blueberry paper pose)     # thumb

cur = list(OPEN)
lock = threading.Lock()

def msg(pos):
    m = JointState(); m.header = Header(); m.header.stamp = rospy.Time.now()
    m.name = NAMES; m.position = pos
    return m

def publisher(pub):
    r = rospy.Rate(30)
    while not rospy.is_shutdown():
        with lock:
            pub.publish(msg(cur))
        r.sleep()

def go(target, steps=60):
    global cur
    start = list(cur)
    r = rospy.Rate(30)
    for i in range(1, steps + 1):
        with lock:
            cur = [a + (b - a) * i / steps for a, b in zip(start, target)]
        r.sleep()

rospy.init_node("grape_pose_hold", anonymous=True)
pub = rospy.Publisher(TOPIC, JointState, queue_size=10)
rospy.sleep(1.0)
threading.Thread(target=publisher, args=(pub,), daemon=True).start()
print("Hand OPEN. Commands: p = pinch, o = open, q = quit")
try:
    while True:
        k = input("> ").strip().lower()
        if k == "p":  go(PINCH); print("PINCH - holding. Adjust cameras in MVS.")
        elif k == "o": go(OPEN);  print("OPEN")
        elif k == "q": break
except (KeyboardInterrupt, EOFError):
    pass
go(OPEN); print("Opened. Bye.")
