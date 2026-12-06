"""
config.py - all settings of the project (video / marker, IMU, GUI) in one place.
"""

import cv2

# -----------------------------------------------------------------------------
# Video / ArUco marker  (same marker as in lecture notebook 01: marker_42.png)
# -----------------------------------------------------------------------------
# Marker A: the ArUco dictionary it was printed from and its ID inside that dictionary
ARUCO_DICTIONARY = cv2.aruco.DICT_6X6_250
MARKER_ID = 42

# Real side length of the printed markers (black square) in metres. BOTH markers
# must have this size. It is used to convert pixels into metres:
#     metres per pixel = MARKER_LENGTH_M / marker size in the image [px]
# Measure your print with a ruler - a wrong value scales every position and velocity!
MARKER_LENGTH_M = 0.11

# Direction of travel in the video. This makes "forward" always positive in the x signal.
#   None = detect automatically: the last change of direction is always from backward
#          to forward (the final pull), so the LAST movement before the sled leaves
#          the picture is forward.
#   +1   = force: the sled moves to the RIGHT in the video
#   -1   = force: the sled moves to the LEFT
# If this is wrong, the "maximum extension" is found at the most FORWARD point instead.
VIDEO_FORWARD_SIGN = None

# Automatic direction detection: a change of direction only counts if the sled moves
# back by more than VIDEO_FORWARD_TURN_M [m] (smaller wiggles are noise). If the last
# movement is shorter than VIDEO_FORWARD_MIN_MOVEMENT_M [m], a warning is shown,
# because the detected direction may then be wrong.
VIDEO_FORWARD_TURN_M = 0.05
VIDEO_FORWARD_MIN_MOVEMENT_M = 0.10

# TWO different markers of the SAME size are glued to the sled, a fixed distance
# apart. If one of them is hidden (arm, body, glare), the other one still gives the
# sled position.
#   Marker A = marker_42.png : ID 42,  dictionary DICT_6X6_250      (ARUCO_DICTIONARY / MARKER_ID above)
#   Marker B = marker.png    : ID 100, dictionary DICT_ARUCO_ORIGINAL
# The two images come from DIFFERENT ArUco dictionaries, so the video is searched
# once per dictionary. (If you print two markers of the same dictionary, put the same
# dictionary here.) The markers are told apart by their ID.
# TWO COPIES OF THE SAME MARKER (e.g. the test videos with two marker_42.png): set B to the
# same dictionary and ID as A (the commented lines below). The two copies are then told
# apart by their position.
MARKER_B_DICTIONARY = cv2.aruco.DICT_ARUCO_ORIGINAL
MARKER_B_ID = 100
# MARKER_B_DICTIONARY = cv2.aruco.DICT_6X6_250
# MARKER_B_ID = 42

# Distance from the centre of marker A to the centre of marker B, as seen in the
# image: (dx, dy) in metres, dx > 0 = B is to the right of A, dy > 0 = B is below A.
# None = measure it automatically from the frames where both markers are visible.
# Only needed as a backup if both markers are never visible together.
MARKER_B_OFFSET_M = None

# At least this many frames must show both markers to measure their distance.
VIDEO_MIN_PAIR_FRAMES = 5
# If they are NEVER seen together, the distance is estimated from the frames where one
# marker takes over from the other (A in one frame, only B in the next). At least this many.
VIDEO_MIN_HANDOVERS = 2

# --- when the detector misses a marker (blur, glare) ---
# 1) a second try on a contrast-enhanced image (True / False)
VIDEO_RETRY_ENHANCED = True
# 2) the marker is followed with optical flow from its last known position,
#    for at most this long [s]. After that the gap stays empty (or is interpolated
#    if it is shorter than VIDEO_MAX_GAP_S).
VIDEO_MAX_TRACK_S = 0.30
# A followed marker must still look like a marker: the black/white contrast around it must be at
# least this fraction of the contrast when it was last detected (otherwise it is declared lost).
VIDEO_TRACK_MIN_CONTRAST = 0.3

# --- speed of the video tracking ---
# The markers are searched in a smaller picture (width at most this many pixels).
# None = search the full-size picture (slow). Use None only if the markers are very small.
VIDEO_MAX_DETECT_WIDTH = 960
# Once the markers are known, only the area around them is searched. The margin around the
# markers is this many marker sizes (a bigger value = safer for fast movement, but slower).
VIDEO_SEARCH_MARGIN = 1.5
# The whole picture is searched anyway every N frames (to find a marker that was lost) ...
VIDEO_FULL_SEARCH_EVERY = 15
# ... and always while no marker is known.

# Frame rate that is used ONLY if the video file does not report a valid one.
VIDEO_FALLBACK_FPS = 60.0

# Short gaps (marker hidden / missed by the detector) up to this length [s] are
# filled by linear interpolation. Longer gaps stay NaN ("no data").
VIDEO_MAX_GAP_S = 0.20

# x and y are measured relative to the median of the first N frames with a marker
# (= start position of the sled, x = 0, y = 0).
VIDEO_ORIGIN_N_FRAMES = 10

# --- shown time range (GUI measurement plots and PDF report) ---
# The long rest before the start and the time after the sled left the picture are not shown.
# The sled "starts moving" when it is more than this far [m] from its start position ...
VIDEO_MOVEMENT_THRESHOLD_M = 0.02
# ... and the plots start this long [s] before that and end this long [s] after the last
# frame with a sled position.
PLOT_MARGIN_BEFORE_S = 1.0
PLOT_MARGIN_AFTER_S = 1.0

# --- maximum extension in the video (event_detection/video.py) ---
# Moving-average window [s] applied to x before looking for the event.
VIDEO_EVENT_SMOOTH_S = 0.10
# A minimum only counts if x is the lowest value within +/- this window [s].
VIDEO_EVENT_MIN_WINDOW_S = 0.30
# The extension must be at least this deep [m] compared with the swings around it.
VIDEO_EVENT_MIN_PROMINENCE_M = 0.02
# How far back [s] we look for the preceding forward swing.
VIDEO_EVENT_LOOKBACK_S = 1.5

# --- maximum extension in the IMU (event_detection/imu.py, detect_imu_event) ---
# In the IMU the maximum extension is the moment where the forward VELOCITY (= integral
# of the forward acceleration) changes from backward (-) to forward (+) before the pull.
# The sled must have moved backwards at least this fast [m/s] before that moment ...
IMU_EVENT_MIN_BACK_SPEED_MS = 0.15
# ... and the sled must move forward at least this fast [m/s] afterwards.
IMU_EVENT_MIN_FWD_SPEED_MS = 0.15
# How far [s] before / after the zero crossing these speeds are searched.
IMU_EVENT_WINDOW_S = 1.5
# The final pull = the biggest forward acceleration, after smoothing over this window [s].
IMU_PULL_SMOOTH_S = 0.10
# The integrated velocity drifts (offset errors, tilt). Everything slower than this frequency [Hz]
# is removed from the velocity. Lower = less filtering (but more drift). The rocking is ~0.2 Hz.
IMU_VELOCITY_HIGHPASS_HZ = 0.05

# -----------------------------------------------------------------------------
# IMU CSV file
# -----------------------------------------------------------------------------
# Names of the columns in the CSV file. Change the right-hand side so that it
# matches the header of YOUR file, e.g. "Acceleration x (m/s^2)" for phyphox.
IMU_COLUMNS = {
    "time": "time",   # time stamp
    "ax": "ax",       # acceleration x  [m/s^2]
    "ay": "ay",       # acceleration y  [m/s^2]
    "az": "az",       # acceleration z  [m/s^2]
    "gx": "gx",       # angular velocity x  [°/s]
    "gy": "gy",       # angular velocity y  [°/s]
    "gz": "gz",       # angular velocity z  [°/s]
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
# Used everywhere (synchronization, GUI plot, analysis). Record at least this long at rest!
IMU_REST_DURATION_S = 1.0

# -----------------------------------------------------------------------------
# GUI
# -----------------------------------------------------------------------------
WINDOW_TITLE = "Luge Start Measurement"   # text in the title bar of the main window
WINDOW_SIZE = "1100x800"                  # width x height in pixels (if it cannot be maximized)

# data/ holds ONLY the input files (shown in the "Recording" list of the GUI).
# A video and an IMU file with the same name belong together, e.g.
#   data/video/test_1.mp4  +  data/imu/test_1.csv
# The paths are built from the location of this file, so the program works no matter
# from which folder it is started. (os is imported as _os so that it is not mistaken
# for a setting when other modules use config.<NAME>.)
import os as _os
PROJECT_FOLDER = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
DATA_FOLDER = _os.path.join(PROJECT_FOLDER, "data")
VIDEO_FOLDER = _os.path.join(DATA_FOLDER, "video")
IMU_FOLDER = _os.path.join(DATA_FOLDER, "imu")
# Saved measurements (button "Save measurement"): one folder per measurement in
# results/ (output, not input -> not in data/; listed in .gitignore, the videos are big)
SAVED_FOLDER = _os.path.join(PROJECT_FOLDER, "results")
