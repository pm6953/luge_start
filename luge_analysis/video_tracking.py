"""
video_tracking.py                 Owner: Ines
=================

Requirement: "Use camera and marker to measure starting movement x, y".

We go through a recorded video frame by frame, find the ArUco marker on the
sled and store its centre position. The detection code is the one from the
lecture notebook "01_ArUco_Marker_Tracking.ipynb".

Result: a dictionary with
    "t" : time of each frame [s]
    "x" : forward displacement of the marker [m]   (NaN if not detected)
    "y" : vertical displacement of the marker [m]  (up = positive)
"""

import cv2
import numpy as np

from . import config


def track_video(video_path, progress_callback=None):
    """Track the marker in every frame of the video file."""

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    # The frame rate defines the time axis of the video: t = frame_number / fps
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ArUco detector, exactly as in the lecture notebook
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICTIONARY)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    x_px, y_px = [], []    # marker centre in pixels for every frame
    side_px = []           # side length of the marker in pixels (for the scale)

    while True:
        ret, frame = cap.read()
        if not ret:        # no more frames -> end of the video
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = detector.detectMarkers(gray)

        # Look for OUR marker among all detected markers
        found = False
        if ids is not None:
            for marker_corners, marker_id in zip(corners, ids.flatten()):
                if marker_id == config.MARKER_ID:
                    pts = marker_corners.reshape(-1, 2)    # 4 corners, shape (4, 2)
                    cx, cy = pts.mean(axis=0)              # centre = mean of the corners
                    x_px.append(cx)
                    y_px.append(cy)
                    # length of the side between corner 0 and corner 1
                    side_px.append(np.linalg.norm(pts[0] - pts[1]))
                    found = True
                    break

        if not found:
            # Marker not visible in this frame -> store "no value"
            x_px.append(np.nan)
            y_px.append(np.nan)

        if progress_callback is not None:
            progress_callback(len(x_px), n_frames)

    cap.release()

    x_px = np.array(x_px)
    y_px = np.array(y_px)
    if np.all(np.isnan(x_px)):
        raise RuntimeError(f"Marker {config.MARKER_ID} was not found in the video.")

    # --- pixels -> metres ---------------------------------------------------
    # We know the real size of the marker, so we know how many metres one
    # pixel is. The median over all frames ignores single bad detections.
    metres_per_pixel = config.MARKER_LENGTH_M / np.median(side_px)

    # Position relative to the first frame in which the marker was found
    first = np.where(~np.isnan(x_px))[0][0]
    x = (x_px - x_px[first]) * metres_per_pixel * config.VIDEO_FORWARD_SIGN
    y = -(y_px - y_px[first]) * metres_per_pixel   # image y points DOWN -> minus

    t = np.arange(len(x)) / fps
    return {"t": t, "x": x, "y": y}
