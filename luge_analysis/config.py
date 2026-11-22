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

# Two identical markers (same ID, same size) are glued to the sled, a fixed
# distance apart. If one of them is hidden, the other one is still visible.
# (The code finds ONE sled position from either one or both of them.)
# The distance between the two markers is measured automatically from the
# frames where both are visible. At least this many frames must show both.
VIDEO_MIN_PAIR_FRAMES = 5

# Frame rate that is used ONLY if the video file does not report a valid one.
VIDEO_FALLBACK_FPS = 60.0

# Short gaps (marker hidden / missed by the detector) up to this length [s] are
# filled by linear interpolation. Longer gaps stay NaN ("no data").
VIDEO_MAX_GAP_S = 0.20

# x and y are measured relative to the median of the first N frames with marker.
VIDEO_ORIGIN_N_FRAMES = 10

# --- maximum extension in the video (event_detection/video.py) ---
# Moving-average window [s] applied to x before looking for the event.
VIDEO_EVENT_SMOOTH_S = 0.10
# A minimum only counts if x is the lowest value within +/- this window [s].
VIDEO_EVENT_MIN_WINDOW_S = 0.30
# The extension must be at least this deep [m] compared with the swings around it.
VIDEO_EVENT_MIN_PROMINENCE_M = 0.02
# How far back [s] we look for the preceding forward swing.
VIDEO_EVENT_LOOKBACK_S = 1.5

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

# Folders with the saved recordings (shown in the "Recording" list of the GUI).
# A video and an IMU file with the same name belong together, e.g.
#   data/Video_recordings/test_1.mp4  +  data/imu/test_1.csv
import os as _os
DATA_FOLDER = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "data")
VIDEO_FOLDER = _os.path.join(DATA_FOLDER, "Video_recordings")
IMU_FOLDER = _os.path.join(DATA_FOLDER, "imu")
# Saved measurements (button "Save measurement"): one folder per measurement
SAVED_FOLDER = _os.path.join(DATA_FOLDER, "saved")
