"""
video_tracking.py                 Owner: Ines
=================

Requirement: "Use camera and marker to measure starting movement x, y".

We go through a recorded video frame by frame, find the ArUco marker on the
sled and store its centre position. The detection code is the one from the
lecture notebook "01_ArUco_Marker_Tracking.ipynb".

Result: a dictionary with
    "t" : time of each frame [s], starting at 0
    "x" : forward displacement of the marker [m]   (NaN if not detected)
    "y" : vertical displacement of the marker [m]  (up = positive)
plus some extra information (the GUI ignores it, but it is useful for checks):
    "detected"       : True for frames where the marker was really found
    "fps"            : frame rate used for the time axis
    "detection_rate" : fraction of frames with marker (0..1)
    "scale_m_per_px" : metres per pixel used for the conversion
    "warnings"       : list of text warnings (empty if everything is fine)

Pixel -> metre conversion is only correct if the marker moves in a plane that
is parallel to the camera (camera looks perpendicular at the side of the sled).
"""

import warnings

import cv2
import numpy as np

from . import config


def _fill_short_gaps(values, max_gap):
    """Linear interpolation over NaN gaps of at most `max_gap` frames.

    Gaps at the very start / end, or longer than max_gap, stay NaN.
    """
    out = values.copy()
    is_nan = np.isnan(values)
    n = len(values)
    i = 0
    while i < n:
        if not is_nan[i]:
            i += 1
            continue
        j = i                       # find the end of this gap (samples i .. j-1)
        while j < n and is_nan[j]:
            j += 1
        if i > 0 and j < n and (j - i) <= max_gap:
            out[i:j] = np.interp(np.arange(i, j), [i - 1, j], [values[i - 1], values[j]])
        i = j
    return out


def track_video(video_path, progress_callback=None):
    """Track the marker in every frame of the video file."""

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    warn_list = []

    # The frame rate defines the time axis of the video: t = frame_number / fps
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 1:
        fps = float(config.VIDEO_FALLBACK_FPS)
        warn_list.append(f"Video reports no valid frame rate - using {fps} fps.")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ArUco detector, as in the lecture notebook (+ sub-pixel corner refinement)
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICTIONARY)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    x_px, y_px = [], []    # marker centre in pixels for every frame (NaN = not found)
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
                    # mean length of the 4 sides of the marker
                    side_px.append(np.mean([np.linalg.norm(pts[k] - pts[(k + 1) % 4])
                                            for k in range(4)]))
                    found = True
                    break

        if not found:
            # Marker not visible in this frame -> store "no value"
            x_px.append(np.nan)
            y_px.append(np.nan)

        if progress_callback is not None:
            progress_callback(len(x_px), n_frames)

    cap.release()

    if len(x_px) == 0:
        raise RuntimeError(f"The video contains no readable frames: {video_path}")

    x_px = np.array(x_px)
    y_px = np.array(y_px)
    detected = ~np.isnan(x_px)
    if not detected.any():
        raise RuntimeError(
            f"Marker {config.MARKER_ID} was not found in the video. Check marker size in the "
            "image, blur, lighting, and MARKER_ID / ARUCO_DICTIONARY in config.py.")

    detection_rate = float(detected.mean())
    if detection_rate < 0.8:
        warn_list.append(f"Marker found in only {detection_rate:.0%} of the frames - "
                         "results may be unreliable.")

    # --- pixels -> metres ---------------------------------------------------
    # We know the real size of the marker, so we know how many metres one
    # pixel is. The median over all frames ignores single bad detections.
    metres_per_pixel = config.MARKER_LENGTH_M / np.median(side_px)

    # Bridge short gaps (marker briefly hidden or missed)
    max_gap = max(1, int(round(config.VIDEO_MAX_GAP_S * fps)))
    x_filled = _fill_short_gaps(x_px, max_gap)
    y_filled = _fill_short_gaps(y_px, max_gap)

    # Position relative to the start: median of the first frames with marker
    first = np.where(detected)[0][:config.VIDEO_ORIGIN_N_FRAMES]
    x0, y0 = np.median(x_px[first]), np.median(y_px[first])
    x = (x_filled - x0) * metres_per_pixel * config.VIDEO_FORWARD_SIGN
    y = -(y_filled - y0) * metres_per_pixel   # image y points DOWN -> minus

    t = np.arange(len(x)) / fps

    for message in warn_list:
        warnings.warn(message)

    return {"t": t, "x": x, "y": y,
            "detected": detected, "fps": float(fps), "detection_rate": detection_rate,
            "scale_m_per_px": float(metres_per_pixel), "warnings": warn_list}
