"""
config.py
=========

Central place for all parameters of the luge start analysis.

Why a separate config file?
    When you record real data you will most likely have to tune a few values
    (marker size, filter cut-off, which IMU axis points forward, ...).
    Keeping them in one file means you do not have to search through the code.

All lengths are in metres, all times in seconds, accelerations in m/s^2 and
angular velocities in rad/s unless stated otherwise.
"""

import cv2

# =============================================================================
# 1. VIDEO / ARUCO MARKER
# =============================================================================

# ArUco dictionary and marker ID. These are the same values as in the lecture
# notebook "01_ArUco_Marker_Tracking.ipynb" (marker_42.png).
ARUCO_DICTIONARY = cv2.aruco.DICT_6X6_250
MARKER_ID = 42

# Real side length of the PRINTED marker (black square only, without the white
# border) in metres. It is used to convert pixels to metres:
#     metres_per_pixel = MARKER_LENGTH_M / (side length of the marker in pixels)
# !!! Measure your printed marker with a ruler and enter the value here !!!
MARKER_LENGTH_M = 0.15

# Direction of travel of the sled in the image:
#   "auto"  -> detected automatically (the sled ends the start further forward
#              than where it started, so the sign of the net displacement tells
#              us the direction)
#   "right" -> sled moves to the right in the image (+x pixel direction)
#   "left"  -> sled moves to the left in the image
VIDEO_FORWARD_DIRECTION = "auto"

# Short gaps (marker not detected for a few frames, e.g. due to motion blur)
# are filled by linear interpolation. Longer gaps stay empty (NaN).
VIDEO_MAX_GAP_FRAMES = 10

# Savitzky-Golay smoothing window (in seconds) for position, velocity and
# acceleration computed from the video. A larger window = smoother but less
# temporal detail.
VIDEO_SMOOTHING_WINDOW_S = 0.15
VIDEO_SMOOTHING_POLYORDER = 3


# =============================================================================
# 2. IMU
# =============================================================================

# Low-pass filter cut-off frequency for the IMU signals (Butterworth, 4th order,
# zero-phase). Human movement during the start is well below 15 Hz.
IMU_LOWPASS_CUTOFF_HZ = 15.0

# The recording must START with the sled at rest for this many seconds.
# The mean acceleration during this period is the sensor bias / gravity
# component and is subtracted before integrating to velocity.
IMU_REST_DURATION_S = 0.5

# Which IMU axis points in the direction of travel (depends on how the sensor
# is mounted on the sled). Can also be changed in the GUI.
IMU_FORWARD_AXIS = "ax"      # one of "ax", "ay", "az"
IMU_FORWARD_SIGN = +1        # +1 or -1 (use -1 if the axis points backwards)

# Standard gravity, used for unit conversion if the CSV is given in "g".
GRAVITY = 9.81

# Names under which the IMU columns may appear in a CSV file.
# Column names are "normalised" before comparison: lower case, units in
# brackets removed and all non-alphanumeric characters removed.
#   e.g. "Acceleration x (m/s^2)" -> "accelerationx"
#        "gyro_X [deg/s]"          -> "gyrox"
# Add your own column names here if the automatic detection fails
# (the GUI also lets you select the columns by hand).
COLUMN_ALIASES = {
    "time": ["time", "t", "timestamp", "zeit", "times", "timesec", "timems",
             "timeus", "millis", "micros", "timestampms", "timestamps"],
    "ax": ["ax", "accx", "accelx", "accelerationx", "accelerometerx",
           "linearaccelerationx", "linearaccx", "accelerationwithgx", "aclx",
           "xacc", "beschleunigungx"],
    "ay": ["ay", "accy", "accely", "accelerationy", "accelerometery",
           "linearaccelerationy", "linearaccy", "accelerationwithgy", "acly",
           "yacc", "beschleunigungy"],
    "az": ["az", "accz", "accelz", "accelerationz", "accelerometerz",
           "linearaccelerationz", "linearaccz", "accelerationwithgz", "aclz",
           "zacc", "beschleunigungz"],
    "gx": ["gx", "gyrx", "gyrox", "gyroscopex", "wx", "omegax",
           "angularvelocityx", "rotx", "rotationratex", "xgyro", "drehratex"],
    "gy": ["gy", "gyry", "gyroy", "gyroscopey", "wy", "omegay",
           "angularvelocityy", "roty", "rotationratey", "ygyro", "drehratey"],
    "gz": ["gz", "gyrz", "gyroz", "gyroscopez", "wz", "omegaz",
           "angularvelocityz", "rotz", "rotationratez", "zgyro", "drehratez"],
}

# Human readable labels for the GUI / plots
SIGNAL_LABELS = {
    "ax": "a_x", "ay": "a_y", "az": "a_z",
    "gx": "ω_x", "gy": "ω_y", "gz": "ω_z",
}


# =============================================================================
# 3. EVENT DETECTION + SYNCHRONISATION
# =============================================================================

# The IMU "maximum extension" event is searched at most this many seconds
# before the main pull acceleration peak (see event_detection.py).
IMU_EVENT_MAX_BEFORE_PEAK_S = 0.6

# Optional refinement by cross-correlation of the forward acceleration
# measured by the IMU and the acceleration derived from the video.
XCORR_MAX_LAG_S = 0.5        # search +- this lag around the event-based offset
XCORR_RESAMPLE_HZ = 200.0    # common sampling rate used for the correlation
XCORR_LOWPASS_HZ = 6.0       # IMU low-pass before correlation (video acc is smooth)
