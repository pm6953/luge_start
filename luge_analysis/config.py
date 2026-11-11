"""
config.py
=========

All settings of the project in one place.
If your recording looks different (other marker size, other CSV column
names, sensor mounted differently, ...) you only have to change this file.

Everyone changes only their own section:
    Video / marker  -> Ines
    IMU             -> Julius
    GUI             -> Pia
"""

import cv2

# -----------------------------------------------------------------------------
# Video / ArUco marker  (same marker as in lecture notebook 01: marker_42.png)
# Owner: Ines
# -----------------------------------------------------------------------------
ARUCO_DICTIONARY = cv2.aruco.DICT_6X6_250
MARKER_ID = 42

# Real side length of the printed marker (black square) in metres.
# Used to convert pixels into metres. Measure your print with a ruler!
MARKER_LENGTH_M = 0.15

# +1 if the sled moves to the RIGHT in the video, -1 if it moves to the LEFT.
# This makes "forward" always positive in the x signal.
VIDEO_FORWARD_SIGN = +1

# -----------------------------------------------------------------------------
# IMU CSV file
# Owner: Julius
# -----------------------------------------------------------------------------
# Names of the columns in the CSV file. Change the right-hand side so that it
# matches the header of YOUR file, e.g. "Acceleration x (m/s^2)" for phyphox.
IMU_COLUMNS = {
    "time": "time",   # time stamp
    "ax": "ax",       # acceleration x  [m/s^2]
    "ay": "ay",       # acceleration y  [m/s^2]
    "az": "az",       # acceleration z  [m/s^2]
    "gx": "gx",       # angular velocity x  [rad/s]
    "gy": "gy",       # angular velocity y  [rad/s]
    "gz": "gz",       # angular velocity z  [rad/s]
}

# Factor that converts the time column into seconds
# (1.0 if the file is in seconds, 0.001 if it is in milliseconds).
IMU_TIME_TO_SECONDS = 1.0

# Which IMU axis points in the direction of travel, and its sign
# (-1 if the axis points backwards).
IMU_FORWARD_AXIS = "ax"
IMU_FORWARD_SIGN = +1

# The IMU recording must start with the sled at rest for this many seconds.
# The mean acceleration in this period (sensor offset) is subtracted.
IMU_REST_DURATION_S = 0.5

# -----------------------------------------------------------------------------
# GUI
# Owner: Pia
# -----------------------------------------------------------------------------
WINDOW_TITLE = "Luge Start Measurement"
WINDOW_SIZE = "1100x800"   # width x height in pixels
