"""
video_tracking.py                 Owner: Ines
=================

Requirement: "Use camera and marker to measure starting movement x, y".

We go through a recorded video frame by frame, find the ArUco markers on the
sled and store the position of the sled. The detection code is the one from the
lecture notebook "01_ArUco_Marker_Tracking.ipynb".

TWO MARKERS
    Two identical markers (same ID, same size) are glued to the sled, a fixed
    distance apart. If one is hidden, the other one is still visible.
    Because both have the same ID, the detector cannot tell them apart. So:

      1. In every frame we collect ALL detections with our ID.
      2. In frames where BOTH are seen, the left one is "marker A" and the
         right one is "marker B". From these frames we measure the fixed
         distance between A and B (in pixels).
      3. The "sled position" is the position of marker A.
           - both seen : average of A and (B - distance)   -> less noise
           - one seen  : it could be A or B. We try both ("p" or "p - distance")
                         and take the one closer to the previous sled position.
           - none seen : NaN (short gaps are filled later)

Result: a dictionary with
    "t" : time of each frame [s], starting at 0
    "x" : forward displacement of the sled [m]   (NaN if not detected)
    "y" : vertical displacement of the sled [m]  (up = positive)
plus some extra information (the GUI ignores it, but it is useful for checks):
    "detected"        : True for frames where at least one marker was found
    "n_markers"       : number of markers found in every frame (0, 1 or 2)
    "fps"             : frame rate used for the time axis
    "detection_rate"  : fraction of frames with at least one marker (0..1)
    "pair_rate"       : fraction of frames with both markers (0..1)
    "marker_distance_m" : measured distance between the two markers [m]
    "scale_m_per_px"  : metres per pixel used for the conversion
    "warnings"        : list of text warnings (empty if everything is fine)

Pixel -> metre conversion is only correct if the markers move in a plane that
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


def _find_markers(detector, gray):
    """Return all markers with OUR id in this image.

    Result: list of (cx, cy, side) in pixels, sorted from LEFT to RIGHT.
    (More than 2 markers = something else was detected by mistake; we keep
    the two biggest ones.)
    """
    corners, ids, rejected = detector.detectMarkers(gray)

    found = []
    if ids is not None:
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            if marker_id != config.MARKER_ID:
                continue
            pts = marker_corners.reshape(-1, 2)            # 4 corners, shape (4, 2)
            cx, cy = pts.mean(axis=0)                      # centre = mean of the corners
            # mean length of the 4 sides of the marker
            side = np.mean([np.linalg.norm(pts[k] - pts[(k + 1) % 4]) for k in range(4)])
            found.append((float(cx), float(cy), float(side)))

    if len(found) > 2:
        found = sorted(found, key=lambda m: m[2], reverse=True)[:2]   # 2 biggest
    return sorted(found, key=lambda m: m[0])               # left -> right


def _measure_marker_distance(detections):
    """Distance (dx, dy) in pixels from marker A (left) to marker B (right).

    Uses the median over all frames where both markers were seen.
    Returns None if there are too few such frames.
    """
    diffs = [(d[1][0] - d[0][0], d[1][1] - d[0][1]) for d in detections if len(d) == 2]
    if len(diffs) < config.VIDEO_MIN_PAIR_FRAMES:
        return None
    return np.median(np.array(diffs), axis=0)              # (dx, dy)


def _follow_single_markers(detections, ref, order, distance):
    """Fill `ref` for frames with exactly ONE marker, walking through the frames in `order`.

    The marker could be A (-> sled position = p) or B (-> sled position = p - distance).
    We choose the candidate that is closer to the last known sled position.
    """
    last = None
    for i in order:
        if not np.isnan(ref[i, 0]):            # a frame with both markers: sure position
            last = ref[i].copy()
            continue
        if len(detections[i]) != 1 or last is None:
            continue                           # nothing seen (or no start point yet)
        p = np.array(detections[i][0][:2])
        as_a = p
        as_b = p - distance
        ref[i] = as_a if np.linalg.norm(as_a - last) <= np.linalg.norm(as_b - last) else as_b
        last = ref[i].copy()


def _sled_position_px(detections, distance):
    """Sled position (position of marker A) in pixels for every frame, NaN = unknown."""
    n = len(detections)
    ref = np.full((n, 2), np.nan)

    if distance is None:
        # We never saw both markers together -> we cannot tell them apart.
        # Fallback: use the first detection as the sled position.
        for i, det in enumerate(detections):
            if det:
                ref[i] = det[0][:2]
        return ref

    # Frames with both markers: average of A and (B - distance)
    for i, det in enumerate(detections):
        if len(det) == 2:
            a = np.array(det[0][:2])
            b = np.array(det[1][:2])
            ref[i] = (a + (b - distance)) / 2

    # Frames with one marker: start at a "both" frame and walk forward and backward
    anchor = next(i for i, det in enumerate(detections) if len(det) == 2)
    _follow_single_markers(detections, ref, range(anchor, n), distance)
    _follow_single_markers(detections, ref, range(anchor, -1, -1), distance)
    return ref


def track_video(video_path, progress_callback=None):
    """Track the markers in every frame of the video file."""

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

    # --- pass 1: find the markers in every frame -----------------------------
    detections = []        # one entry per frame: list of (cx, cy, side), left -> right
    while True:
        ret, frame = cap.read()
        if not ret:        # no more frames -> end of the video
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections.append(_find_markers(detector, gray))

        if progress_callback is not None:
            progress_callback(len(detections), n_frames)

    cap.release()

    if len(detections) == 0:
        raise RuntimeError(f"The video contains no readable frames: {video_path}")

    n_markers = np.array([len(d) for d in detections])
    if not (n_markers > 0).any():
        raise RuntimeError(
            f"Marker {config.MARKER_ID} was not found in the video. Check marker size in the "
            "image, blur, lighting, and MARKER_ID / ARUCO_DICTIONARY in config.py.")

    # --- pass 2: one sled position per frame ----------------------------------
    distance = _measure_marker_distance(detections)
    if distance is None:
        warn_list.append("The two markers were never (or almost never) seen together, so the "
                         "distance between them is unknown. A single visible marker is used as "
                         "it is - the position can jump when the other marker takes over.")
    elif abs(distance[0]) < 1:
        warn_list.append("The two markers are at the same x position in the image - check "
                         "that both are really visible and not detected twice.")

    ref = _sled_position_px(detections, distance)
    x_px, y_px = ref[:, 0], ref[:, 1]

    detected = ~np.isnan(x_px)
    detection_rate = float(detected.mean())
    pair_rate = float((n_markers == 2).mean())
    if detection_rate < 0.8:
        warn_list.append(f"Marker found in only {detection_rate:.0%} of the frames - "
                         "results may be unreliable.")

    # --- pixels -> metres ---------------------------------------------------
    # We know the real size of the marker, so we know how many metres one
    # pixel is. The median over all detections ignores single bad detections.
    all_sides = [m[2] for d in detections for m in d]
    metres_per_pixel = config.MARKER_LENGTH_M / np.median(all_sides)

    # Bridge short gaps (both markers hidden or missed)
    max_gap = max(1, int(round(config.VIDEO_MAX_GAP_S * fps)))
    x_filled = _fill_short_gaps(x_px, max_gap)
    y_filled = _fill_short_gaps(y_px, max_gap)

    # Position relative to the start: median of the first frames with marker
    first = np.where(detected)[0][:config.VIDEO_ORIGIN_N_FRAMES]
    x0, y0 = np.median(x_px[first]), np.median(y_px[first])
    x = (x_filled - x0) * metres_per_pixel * config.VIDEO_FORWARD_SIGN
    y = -(y_filled - y0) * metres_per_pixel   # image y points DOWN -> minus

    t = np.arange(len(x)) / fps

    marker_distance_m = None
    if distance is not None:
        marker_distance_m = float(np.hypot(*distance) * metres_per_pixel)

    for message in warn_list:
        warnings.warn(message)

    return {"t": t, "x": x, "y": y,
            "detected": detected, "n_markers": n_markers, "fps": float(fps),
            "detection_rate": detection_rate, "pair_rate": pair_rate,
            "marker_distance_m": marker_distance_m,
            "scale_m_per_px": float(metres_per_pixel), "warnings": warn_list}
