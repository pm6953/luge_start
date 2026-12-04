"""
video_tracking.py                 Owner: Ines
=================

Requirement: "Use camera and marker to measure starting movement x, y".

We go through a recorded video frame by frame, find the ArUco markers on the
sled and store the position of the sled. The detection code is the one from the
lecture notebook "01_ArUco_Marker_Tracking.ipynb".

TWO MARKERS (same size, different ID)
    Two different markers are glued to the sled, a fixed distance apart:
        A = marker_42.png   ID 42,  dictionary DICT_6X6_250
        B = marker.png      ID 100, dictionary DICT_ARUCO_ORIGINAL
    If one is hidden, the other one is still visible. Because the IDs are
    different, the detector tells us which one it sees:

      1. In every frame we search marker A and marker B (one detector per dictionary).
      2. From the frames where both are seen we measure the fixed distance
         from A to B (in pixels).
      3. The "sled position" is the position of marker A:
           - A seen          : the position of A
           - B seen          : the position of B minus the distance A -> B
           - both seen       : the average of the two (less noise)
           - none seen       : NaN (short gaps are filled later)

WHEN A MARKER IS NOT DETECTED (blur, glare, ...)
    a) the detector gets a second try on a contrast-enhanced image,
    b) the marker is followed with optical flow (Lucas-Kanade) from its last
       known position for a short time (config.VIDEO_MAX_TRACK_S),
    c) gaps of at most config.VIDEO_MAX_GAP_S are interpolated,
    d) all longer gaps stay NaN and are reported in "missing_intervals" and as
       a warning (nothing is invented).
    With debug_video_path an annotated video is written, so that you can SEE in
    which frames the markers were found (green), followed (orange) or lost (red).

SPEED (the video is read only ONCE)
    Searching a full HD picture for markers is slow, so
      - the search runs on a smaller picture (config.VIDEO_MAX_DETECT_WIDTH),
      - once a marker is known, only the area around the markers is searched
        (config.VIDEO_SEARCH_MARGIN); the whole picture only every few frames
        (config.VIDEO_FULL_SEARCH_EVERY) and whenever no marker is known.
    If no marker is found at all in the smaller picture, the video is searched
    again at full size.

Result: a dictionary with
    "t" : time of each frame [s], starting at 0
    "x" : forward displacement of the sled [m]   (NaN if unknown)
    "y" : vertical displacement of the sled [m]  (up = positive)
plus some extra information (the GUI ignores it, but it is useful for checks):
    "detected"          : True for frames where the sled position is known
                          (from detection or optical flow, not from interpolation)
    "n_markers"         : number of markers (0, 1 or 2) used in every frame
    "tracked"           : True for frames where a marker came from optical flow
    "fps"               : frame rate used for the time axis
    "detection_rate"    : fraction of frames with at least one marker (0..1)
    "pair_rate"         : fraction of frames with both markers (0..1)
    "marker_distance_m" : measured distance between the two markers [m]
    "scale_m_per_px"    : metres per pixel used for the conversion
    "missing_intervals" : list of (t_start, t_end) [s] without any sled position
    "warnings"          : list of text warnings (empty if everything is fine)

Pixel -> metre conversion is only correct if the markers move in a plane that
is parallel to the camera (camera looks perpendicular at the side of the sled).
"""

import warnings

import cv2
import numpy as np

from . import config

LABELS = ("A", "B")          # A = big marker, B = small marker

# A detection is stored as a tuple: (cx, cy, side, corners, tracked)
#   cx, cy   centre in pixels        side    mean side length in pixels
#   corners  array (4, 2) in pixels  tracked True if it comes from optical flow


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


def _side_lengths(corners):
    """The 4 side lengths of a marker given its 4 corners (shape (4, 2))."""
    return np.array([np.linalg.norm(corners[k] - corners[(k + 1) % 4]) for k in range(4)])


# -----------------------------------------------------------------------------
# Step 1: detection (marker A and marker B are told apart by their ID)
# -----------------------------------------------------------------------------
def _marker_specs():
    """(dictionary, id) of marker A and marker B, as set in config.py."""
    return {"A": (config.ARUCO_DICTIONARY, config.MARKER_ID),
            "B": (config.MARKER_B_DICTIONARY, config.MARKER_B_ID)}


def _make_detectors():
    """One ArUco detector per dictionary: {dictionary: detector}.

    Lecture settings + sub-pixel corners. (Do NOT make the detector search more
    thresholds / smaller markers: that makes it several times slower.)
    """
    detectors = {}
    for dictionary, _ in _marker_specs().values():
        if dictionary in detectors:             # both markers from the same dictionary
            continue
        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX   # sub-pixel corners
        parameters.polygonalApproxAccuracyRate = 0.05   # a bit more tolerant for blurred edges
        detectors[dictionary] = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(dictionary), parameters)
    return detectors


def _same_marker_twice():
    """True if A and B are set to the SAME marker in config.py (two copies of one marker,
    e.g. two printed marker_42.png). They are then told apart by their position, not their ID."""
    specs = _marker_specs()
    return specs["A"] == specs["B"]


def _detect_raw(detectors, gray, origin=(0, 0)):
    """ALL detections of marker A and B in this image: {"A": [marker, ...], "B": [marker, ...]}.

    origin = position of this (cropped) image inside the whole picture, added to the coordinates.
    (With the same marker twice, both lists contain the same detections.)
    """
    specs = _marker_specs()
    found = {"A": [], "B": []}
    for dictionary, detector in detectors.items():
        corners, ids, rejected = detector.detectMarkers(gray)
        if ids is None:
            continue
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            for label, (spec_dictionary, spec_id) in specs.items():
                if spec_dictionary != dictionary or marker_id != spec_id:
                    continue
                pts = marker_corners.reshape(-1, 2) + np.array(origin, dtype=float)   # (4, 2)
                cx, cy = pts.mean(axis=0)                           # centre = mean of the corners
                found[label].append((float(cx), float(cy), float(_side_lengths(pts).mean()), pts, False))
    return found


def _find_markers(detectors, clahe, gray, region, retry_labels):
    """Find all candidate detections in one image (only inside `region` if given).

    A marker that is missing, but that we expect (retry_labels), gets a second try on a
    contrast-enhanced image.
    """
    if region is None:
        crop, origin = gray, (0, 0)
    else:
        x0, y0, x1, y1 = region
        crop, origin = gray[y0:y1, x0:x1], (x0, y0)
    found = _detect_raw(detectors, crop, origin)
    if _same_marker_twice():
        missing = retry_labels and len(found["A"]) < len(retry_labels)
    else:
        missing = any(not found[label] for label in retry_labels)
    if missing and config.VIDEO_RETRY_ENHANCED:
        second = _detect_raw(detectors, clahe.apply(crop), origin)
        for label in LABELS:
            if len(second[label]) > len(found[label]):
                found[label] = second[label]
    return found


def _expected_centres(seen, pair):
    """Where we expect A and B now: their last seen centre, or the other one +/- the distance."""
    exp = dict(seen)
    if pair is not None:
        if exp["A"] is None and exp["B"] is not None:
            exp["A"] = exp["B"] - pair
        if exp["B"] is None and exp["A"] is not None:
            exp["B"] = exp["A"] + pair
    return exp


def _assign(candidates, seen, pair):
    """Choose ONE detection per marker: {"A": marker or None, "B": marker or None}.

    candidates  all detections from _find_markers
    seen        last known centre of each marker (or None)
    pair        vector from the centre of A to the centre of B (or None)

    A false detection or a second copy of a marker must not make the sled position jump,
    so each marker takes the detection closest to where it was last seen.
    """
    exp = _expected_centres(seen, pair)

    def dist(marker, label):
        return np.hypot(marker[0] - exp[label][0], marker[1] - exp[label][1])

    if not _same_marker_twice():
        out = {}
        for label in LABELS:
            cands = candidates[label]
            if not cands:
                out[label] = None
            elif exp[label] is not None:
                out[label] = min(cands, key=lambda m: dist(m, label))
            else:
                out[label] = max(cands, key=lambda m: m[2])          # nothing known: the biggest
        return out

    # --- same marker twice: tell the two copies apart by their position
    cands = sorted(candidates["A"], key=lambda m: -m[2])[:2]          # the two biggest
    known = [label for label in LABELS if exp[label] is not None]
    if not cands:
        return {"A": None, "B": None}
    if len(cands) == 2:
        first, second = cands
        if len(known) == 2:
            swap = dist(first, "A") + dist(second, "B") > dist(second, "A") + dist(first, "B")
        elif len(known) == 1:
            label = known[0]
            nearest_first = dist(first, label) <= dist(second, label)
            swap = nearest_first != (label == "A")
        else:
            swap = first[0] > second[0]                               # nothing known: A = left one
        return {"A": second, "B": first} if swap else {"A": first, "B": second}
    marker = cands[0]
    if len(known) == 2:
        label = "A" if dist(marker, "A") <= dist(marker, "B") else "B"
    elif len(known) == 1:
        # close to the known one (within 3 marker sizes) -> it is that one, else the other one
        label = known[0] if dist(marker, known[0]) < 3 * marker[2] else ("B" if known[0] == "A" else "A")
    else:
        label = "A"
    return {"A": marker if label == "A" else None, "B": marker if label == "B" else None}


def _search_region(last, pair, shape, shift):
    """Where to look for the markers: rectangle (x0, y0, x1, y1), or None = the whole picture.

    last   corners of the markers known from the last frame ({"A": corners or None, ...})
    pair   vector from the centre of A to the centre of B (or None if not known yet)
    shift  how far the markers moved between the last two frames [pixel]
    """
    known = {label: corners for label, corners in last.items() if corners is not None}
    if not known:
        return None
    boxes = list(known.values())
    # The marker that is not known is expected at the known one +/- the distance A -> B
    if pair is not None and len(known) == 1:
        if "A" in known:
            boxes.append(known["A"] + pair)
        else:
            boxes.append(known["B"] - pair)
    points = np.vstack(boxes)
    side = np.mean([_side_lengths(c).mean() for c in known.values()])
    margin = config.VIDEO_SEARCH_MARGIN * side + 2 * shift
    height, width = shape
    x0, x1 = max(0, int(points[:, 0].min() - margin)), min(width, int(points[:, 0].max() + margin) + 1)
    y0, y1 = max(0, int(points[:, 1].min() - margin)), min(height, int(points[:, 1].max() + margin) + 1)
    if x1 - x0 < 30 or y1 - y0 < 30:
        return None
    return x0, y0, x1, y1


def _contrast(gray, corners):
    """How much black / white there is around the marker: standard deviation of the grey values
    in the rectangle around its 4 corners. A real marker has a lot, a plain or textured background little."""
    height, width = gray.shape
    x0, x1 = max(0, int(corners[:, 0].min())), min(width, int(corners[:, 0].max()) + 1)
    y0, y1 = max(0, int(corners[:, 1].min())), min(height, int(corners[:, 1].max()) + 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return 0.0
    return float(gray[y0:y1, x0:x1].std())


def _drop_size_outliers(frames):
    """Remove detections whose size does not fit (both markers have the same size).

    A false detection is usually much smaller or bigger than the real markers.
    Returns the median marker size in pixels.
    """
    sides = [f[label][2] for f in frames for label in LABELS if f[label] is not None]
    median_side = float(np.median(sides))
    for f in frames:
        for label in LABELS:
            if f[label] is not None and not (0.65 * median_side <= f[label][2] <= 1.5 * median_side):
                f[label] = None
    return median_side


# -----------------------------------------------------------------------------
# Step 2: follow a marker with optical flow when the detector misses it
# -----------------------------------------------------------------------------
LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def _track_corners(prev_gray, gray, corners):
    """Move the 4 marker corners from the previous image to this one (optical flow).

    Returns the new corners (4, 2) or None if the result is not trustworthy.
    """
    side = _side_lengths(corners).mean()
    p0 = corners.reshape(-1, 1, 2).astype(np.float32)
    p1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **LK_PARAMS)
    if p1 is None or not status.all():
        return None
    # Forward-backward check: tracking back must return (about) to the start, else it is unreliable.
    # (A blurred image is hard to track, so the limit grows with the marker size.)
    p0_back, status_back, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **LK_PARAMS)
    if p0_back is None or not status_back.all() or np.abs(p0_back - p0).max() > max(1.5, 0.15 * side):
        return None
    new = p1.reshape(4, 2).astype(float)
    # The marker must keep its size (else the corners ran away) ...
    ratio = _side_lengths(new) / _side_lengths(corners)
    if ratio.min() < 0.75 or ratio.max() > 1.33:
        return None
    # ... and all 4 corners must move (almost) the same way, because the marker is a rigid square
    shift = new - corners
    if np.abs(shift - shift.mean(axis=0)).max() > 0.2 * side:
        return None
    return new


def _draw_debug(frame, markers, t, scale):
    """Green = detected, orange = followed by optical flow, red text = nothing found.

    markers are in the coordinates of the searched (smaller) picture; scale = small / full size.
    """
    found_any = False
    for label in LABELS:
        m = markers[label]
        if m is None:
            continue
        found_any = True
        color = (0, 165, 255) if m[4] else (0, 200, 0)               # BGR
        corners = m[3] / scale
        cv2.polylines(frame, [corners.astype(np.int32).reshape(-1, 1, 2)], True, color, 2)
        cv2.putText(frame, label, (int(m[0] / scale) - 6, int(m[1] / scale) + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if not found_any:
        cv2.putText(frame, "NO MARKER", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    cv2.putText(frame, f"t = {t:.2f} s", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


# -----------------------------------------------------------------------------
# Step 4: sled position, gaps
# -----------------------------------------------------------------------------
def _sled_position_px(labeled, distance):
    """Sled position (= position of marker A) in pixels for every frame, NaN = unknown."""
    ref = np.full((len(labeled), 2), np.nan)
    for i, frame in enumerate(labeled):
        # A detected marker is more reliable than a marker followed with optical flow
        use = [label for label in LABELS if frame[label] is not None and not frame[label][4]]
        if not use:
            use = [label for label in LABELS if frame[label] is not None]
        candidates = []
        if "A" in use:
            candidates.append(np.array(frame["A"][:2]))
        if "B" in use:
            shift = distance if distance is not None else 0.0        # unknown distance: B as it is
            candidates.append(np.array(frame["B"][:2]) - shift)      # B minus (A -> B)
        if candidates:
            ref[i] = np.mean(candidates, axis=0)
    return ref


def _handover_distances(labeled):
    """Distance A -> B (pixels) estimated where one marker takes over from the other.

    Used when the two markers are never seen in the same frame: if frame i shows only A
    and frame i+1 only B (or the other way round), the sled hardly moved in between,
    so B(i+1) - A(i) is (almost) the distance A -> B.
    """
    def only(frame):
        seen = [label for label in LABELS if frame[label] is not None and not frame[label][4]]
        return seen[0] if len(seen) == 1 else None

    result = []
    for prev, cur in zip(labeled[:-1], labeled[1:]):
        a, b = only(prev), only(cur)
        if a == "A" and b == "B":
            result.append((cur["B"][0] - prev["A"][0], cur["B"][1] - prev["A"][1]))
        elif a == "B" and b == "A":
            result.append((prev["B"][0] - cur["A"][0], prev["B"][1] - cur["A"][1]))
    return result


def _forward_sign(x_px, detected, metres_per_pixel, warn_list):
    """+1 if the sled moves to the RIGHT in the image, -1 if to the LEFT.

    Uses config.VIDEO_FORWARD_SIGN if it is set (+1 / -1). Otherwise (None) the
    direction is detected. The athlete rocks the sled back and forth, but the LAST
    change of direction is always from backward to forward (the final pull), and
    the sled leaves the picture while still moving forward. So:
      walk back from the last frame where the sled was seen until the movement
      turns around (by more than VIDEO_FORWARD_TURN_M); that last movement is forward.
    (The net displacement "end - start" does NOT work: the camera follows the sled
    and the sled often leaves the picture right after the pull has started.)
    """
    if config.VIDEO_FORWARD_SIGN is not None:
        return int(np.sign(config.VIDEO_FORWARD_SIGN))

    x_m = x_px[detected] * metres_per_pixel           # only frames where the sled was seen
    x_end = x_m[-1]
    tol = config.VIDEO_FORWARD_TURN_M
    extreme, direction = x_end, 0                      # direction of the movement, seen backwards
    for value in x_m[::-1]:
        if direction == 0:
            if abs(value - x_end) > tol:
                direction = np.sign(value - x_end)
                extreme = value
        elif (value - extreme) * direction > 0:
            extreme = value                            # still the same movement
        elif abs(value - extreme) > tol:
            break                                      # turning point found
    movement_m = x_end - extreme                       # the last movement (forward)
    sign = 1 if movement_m >= 0 else -1
    if abs(movement_m) < config.VIDEO_FORWARD_MIN_MOVEMENT_M:
        warn_list.append(
            f"Direction of travel detected automatically, but the last movement is only "
            f"{abs(movement_m):.2f} m long - the direction ({'right' if sign > 0 else 'left'}) "
            "may be wrong. If so, set VIDEO_FORWARD_SIGN = +1 or -1 in config.py.")
    return sign


def _nan_intervals(x, t, fps):
    """List of (t_start, t_end) where x is NaN."""
    intervals = []
    is_nan = np.isnan(x)
    i = 0
    while i < len(x):
        if is_nan[i]:
            j = i
            while j < len(x) and is_nan[j]:
                j += 1
            intervals.append((float(t[i]), float(t[j - 1] + 1 / fps)))
            i = j
        else:
            i += 1
    return intervals


def _scan_video(video_path, fps, n_frames, scale, progress_callback, debug_video_path):
    """Go through the video ONCE: find the markers, follow lost ones with optical flow.

    Returns a list with one entry per frame: {"A": marker or None, "B": marker or None}
    with the coordinates in pixels of the ORIGINAL video picture.
    """
    cap = cv2.VideoCapture(str(video_path))
    detectors = _make_detectors()
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    max_age = int(round(config.VIDEO_MAX_TRACK_S * fps))

    labeled = []
    last = {"A": None, "B": None}       # corners of the last known position of each marker
    age = {"A": 0, "B": 0}              # for how many frames it was followed (not detected) already
    contrast = {"A": 0.0, "B": 0.0}     # contrast around the marker when it was last DETECTED
    centre = {"A": None, "B": None}     # centre in the last frame
    seen = {"A": None, "B": None}       # last centre where each marker was ever seen (kept in gaps)
    pair = None                        # vector from the centre of A to the centre of B
    shift = 0.0                         # how far the markers moved between the last two frames
    prev_gray = None
    writer = None

    while True:
        ret, frame = cap.read()
        if not ret:        # no more frames -> end of the video
            break
        i = len(labeled)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # --- where to look: around the known markers, the whole picture only now and then
        region = _search_region(last, pair, gray.shape, shift)
        if i % config.VIDEO_FULL_SEARCH_EVERY == 0:
            region = None
        expected = [label for label in LABELS if last[label] is not None]
        if i < 10:                                       # lock on to the markers at the start
            expected = list(LABELS)
        found = _assign(_find_markers(detectors, clahe, gray, region, expected), seen, pair)

        # --- a marker the detector missed: follow it with optical flow (for a short time)
        for label in LABELS:
            marker = found[label]
            if marker is not None:
                last[label], age[label] = marker[3], 0
                contrast[label] = _contrast(gray, marker[3])
            elif last[label] is not None and prev_gray is not None and age[label] < max_age:
                new = _track_corners(prev_gray, gray, last[label])
                # The followed marker must still LOOK like a marker. Without this, a hidden marker
                # would be "followed" on the static background and the position would be wrong.
                if new is None or _contrast(gray, new) < config.VIDEO_TRACK_MIN_CONTRAST * contrast[label]:
                    last[label] = None                   # lost
                else:
                    c = new.mean(axis=0)
                    found[label] = (float(c[0]), float(c[1]), float(_side_lengths(new).mean()), new, True)
                    last[label], age[label] = new, age[label] + 1
            else:
                last[label] = None

        # --- remember the movement (for the size of the search region) and the distance A -> B
        moves = [np.hypot(found[l][0] - centre[l][0], found[l][1] - centre[l][1])
                 for l in LABELS if found[l] is not None and centre[l] is not None]
        if moves:
            shift = max(moves)
        for label in LABELS:
            centre[label] = None if found[label] is None else np.array(found[label][:2])
            if centre[label] is not None:
                seen[label] = centre[label]
        if found["A"] is not None and found["B"] is not None and not found["A"][4] and not found["B"][4]:
            pair = centre["B"] - centre["A"]

        if debug_video_path is not None:
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(str(debug_video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (width, height))
            _draw_debug(frame, found, i / fps, scale)
            writer.write(frame)

        # back to the pixels of the original picture
        labeled.append({label: None if m is None else
                        (m[0] / scale, m[1] / scale, m[2] / scale, m[3] / scale, m[4])
                        for label, m in found.items()})
        prev_gray = gray
        if progress_callback is not None:
            progress_callback(len(labeled), n_frames)

    cap.release()
    if writer is not None:
        writer.release()
    return labeled


def track_video(video_path, progress_callback=None, debug_video_path=None):
    """Track the markers in every frame of the video file.

    debug_video_path: optional file name (e.g. "debug.mp4"); an annotated video is written there.
    """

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
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()

    # --- the video is read once; the markers are searched in a smaller picture -------
    max_width = config.VIDEO_MAX_DETECT_WIDTH
    scale = 1.0 if not max_width or width <= max_width else max_width / width
    labeled = _scan_video(video_path, fps, n_frames, scale, progress_callback, debug_video_path)
    if len(labeled) == 0:
        raise RuntimeError(f"The video contains no readable frames: {video_path}")

    if scale < 1.0 and not any(f[label] is not None for f in labeled for label in LABELS):
        # Nothing found in the small picture: the markers may be too small there -> full size
        warn_list.append("No marker found in the reduced picture - searched again at full size "
                         "(slower). Set VIDEO_MAX_DETECT_WIDTH = None in config.py to always do this.")
        labeled = _scan_video(video_path, fps, n_frames, 1.0, progress_callback, debug_video_path)

    if not any(f[label] is not None for f in labeled for label in LABELS):
        raise RuntimeError(
            f"Neither marker A (ID {config.MARKER_ID}) nor marker B (ID {config.MARKER_B_ID}) was found "
            "in the video. Check marker size in the image, blur, lighting, and the IDs / dictionaries "
            "in config.py.")

    median_side = _drop_size_outliers(labeled)

    for label, spec in _marker_specs().items():
        if not any(f[label] is not None for f in labeled):
            warn_list.append(f"Marker {label} (ID {spec[1]}) was never found in the video - "
                             "only the other marker is used.")

    # --- pixels -> metres: both markers have the same real size -----------------
    metres_per_pixel = float(config.MARKER_LENGTH_M / median_side)
    scales = {}
    for label in LABELS:
        sides = [f[label][2] for f in labeled if f[label] is not None]
        if sides:
            scales[label] = np.median(sides)
    if len(scales) == 2 and abs(scales["A"] / scales["B"] - 1) > 0.15:
        warn_list.append("Marker A and marker B look different in size (more than 15 %) - are both "
                         "printed with the same size? The scale may be wrong.")

    # --- distance A -> B in pixels (frames where both were detected) --------------
    pairs = [(f["B"][0] - f["A"][0], f["B"][1] - f["A"][1])
             for f in labeled if f["A"] is not None and f["B"] is not None]
    if len(pairs) >= config.VIDEO_MIN_PAIR_FRAMES:
        distance = np.median(np.array(pairs), axis=0)              # (dx, dy)
    elif config.MARKER_B_OFFSET_M is not None:
        distance = np.array(config.MARKER_B_OFFSET_M, dtype=float) / metres_per_pixel
    elif len(handover := _handover_distances(labeled)) >= config.VIDEO_MIN_HANDOVERS:
        distance = np.median(np.array(handover), axis=0)
        warn_list.append(f"The two markers were never detected together; their distance was estimated "
                         f"from {len(handover)} frames where one marker takes over from the other.")
    else:
        distance = None
        if all(any(f[label] is not None for f in labeled) for label in LABELS):
            warn_list.append("The two markers were (almost) never detected together, so their distance is "
                             "unknown. Marker B is used as it is: the position can JUMP where the other "
                             "marker takes over. Fix: make sure both are visible for a few frames "
                             "(e.g. at rest at the start), or set MARKER_B_OFFSET_M in config.py.")

    # --- one sled position per frame ------------------------------------------
    ref = _sled_position_px(labeled, distance)
    x_px, y_px = ref[:, 0], ref[:, 1]
    detected = ~np.isnan(x_px)

    n_markers = np.array([sum(f[label] is not None for label in LABELS) for f in labeled])
    tracked = np.array([any(f[label] is not None and f[label][4] for label in LABELS)
                        for f in labeled])
    detection_rate = float(detected.mean())
    pair_rate = float((n_markers == 2).mean())
    if not detected.any():
        raise RuntimeError("No sled position could be determined (see the warnings above).")
    if detection_rate < 0.8:
        warn_list.append(f"Marker found in only {detection_rate:.0%} of the frames - "
                         "results may be unreliable.")

    # Bridge short gaps (both markers hidden or missed)
    max_gap = max(1, int(round(config.VIDEO_MAX_GAP_S * fps)))
    x_filled = _fill_short_gaps(x_px, max_gap)
    y_filled = _fill_short_gaps(y_px, max_gap)

    # Position relative to the start: median of the first frames with marker
    first = np.where(detected)[0][:config.VIDEO_ORIGIN_N_FRAMES]
    x0, y0 = np.median(x_px[first]), np.median(y_px[first])
    forward_sign = _forward_sign(x_px, detected, metres_per_pixel, warn_list)
    x = (x_filled - x0) * metres_per_pixel * forward_sign
    y = -(y_filled - y0) * metres_per_pixel   # image y points DOWN -> minus

    t = np.arange(len(x)) / fps

    # --- where is there still no data? ---------------------------------------------
    missing = _nan_intervals(x, t, fps)
    if missing:
        text = ", ".join(f"{a:.2f}-{b:.2f} s" for a, b in missing[:6])
        warn_list.append(
            f"No sled position at: {text}{' ...' if len(missing) > 6 else ''}. "
            "If this is not at the very start / end (sled not yet / no longer in the picture), "
            "improve the recording: shorter exposure time (less motion blur), more light, "
            "markers where arms and body cannot cover them, bigger markers. "
            "Use debug_video_path to see these frames.")

    marker_distance_m = None
    if distance is not None:
        marker_distance_m = float(np.hypot(*distance) * metres_per_pixel)

    for message in warn_list:
        warnings.warn(message)

    return {"t": t, "x": x, "y": y,
            "detected": detected, "n_markers": n_markers, "tracked": tracked,
            "fps": float(fps), "detection_rate": detection_rate, "pair_rate": pair_rate,
            "forward_sign": forward_sign,
            "marker_distance_m": marker_distance_m, "scale_m_per_px": metres_per_pixel,
            "missing_intervals": missing, "warnings": warn_list}
print("VIDEO_FORWARD_SIGN =", config.VIDEO_FORWARD_SIGN)