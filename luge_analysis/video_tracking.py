"""
video_tracking.py
=================

Track the ArUco marker on the luge in a recorded video file and convert the
marker position into a displacement signal x(t), y(t) in metres.

The detection itself is taken directly from the lecture notebook
"01_ArUco_Marker_Tracking.ipynb":

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    parameters = cv2.aruco.DetectorParameters()
    detector   = cv2.aruco.ArucoDetector(aruco_dict, parameters)
    corners, ids, rejected = detector.detectMarkers(gray)
    cx, cy = marker_corners.reshape(-1, 2).mean(axis=0)

What we add on top of the notebook:
    1. Loop over ALL frames of a video FILE (instead of the live webcam) and
       store the marker centre of every frame together with its time stamp.
    2. Only accept the marker with our ID (42), ignore other markers.
    3. Fill short gaps (marker not found for a few frames) by interpolation.
    4. Convert pixels -> metres using the known printed marker size.
    5. Smooth the position and compute velocity and acceleration
       (Savitzky-Golay filter). The video acceleration is later used to check
       the synchronisation against the IMU.

Coordinate system of the result:
    x_m : displacement in the direction of travel  (forward = positive)
    y_m : vertical displacement                     (up = positive)
    Both are relative to the marker position in the first valid frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np
from scipy.signal import savgol_filter

from . import config


# =============================================================================
# Data container
# =============================================================================
@dataclass
class VideoTrack:
    """All results of tracking the marker in one video."""

    video_path: str
    fps: float
    n_frames: int
    width: int
    height: int

    # --- raw tracking result (one entry per frame) ---------------------------
    t: np.ndarray                    # time of each frame [s] = frame_index / fps
    x_px: np.ndarray                 # marker centre x [pixel], NaN = not detected
    y_px: np.ndarray                 # marker centre y [pixel], NaN = not detected
    side_px: np.ndarray              # mean side length of the marker [pixel]
    corners: list = field(repr=False)  # per frame: (4, 2) corner array or None

    # --- processed signals (filled by process_track) -------------------------
    metres_per_px: float = np.nan
    forward_sign: int = 1            # +1: sled moves to the right in the image
    x_m: Optional[np.ndarray] = None   # forward displacement [m] (smoothed)
    y_m: Optional[np.ndarray] = None   # vertical displacement [m] (smoothed)
    vx: Optional[np.ndarray] = None    # forward velocity [m/s]
    ax: Optional[np.ndarray] = None    # forward acceleration [m/s^2]

    @property
    def detected(self) -> np.ndarray:
        """Boolean array: was the marker detected in this frame (before gap filling)?"""
        return np.array([c is not None for c in self.corners])

    @property
    def detection_rate(self) -> float:
        """Fraction of frames in which the marker was found (0..1)."""
        if self.n_frames == 0:
            return 0.0
        return float(np.mean(self.detected))


# =============================================================================
# Detection of a single frame (code from lecture notebook 01)
# =============================================================================
def create_aruco_detector() -> cv2.aruco.ArucoDetector:
    """Create the ArUco detector exactly as shown in the lecture notebook."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICTIONARY)
    # DetectorParameters are tuned for marker detection quality.
    parameters = cv2.aruco.DetectorParameters()
    # Sub-pixel corner refinement gives a more precise (less "jumpy") centre.
    # This is a small but useful addition to the notebook version.
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(aruco_dict, parameters)


def detect_marker(frame_bgr: np.ndarray,
                  detector: cv2.aruco.ArucoDetector,
                  marker_id: int = config.MARKER_ID):
    """
    Detect OUR marker (marker_id) in one video frame.

    Returns
    -------
    center : np.ndarray of shape (2,) or None
        Marker centre (x, y) in pixels = mean of the 4 corners.
    corners : np.ndarray of shape (4, 2) or None
        The 4 corner points of the marker (needed for the overlay and for the
        pixel -> metre scale).
    """
    # The detector works on grey images (see notebook).
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # corners: positions of the marker corners
    # ids:     IDs of detected markers (None if nothing was found)
    corners, ids, _rejected = detector.detectMarkers(gray)
    if ids is None:
        return None, None

    # There may be several markers in the image -> only keep ours.
    for marker_corners, found_id in zip(corners, ids.flatten()):
        if int(found_id) == marker_id:
            pts = marker_corners.reshape(-1, 2)   # always (4, 2)
            center = pts.mean(axis=0)             # same as in the notebook
            return center, pts
    return None, None


def marker_side_length_px(corners: np.ndarray) -> float:
    """Mean length of the 4 sides of the marker in pixels."""
    # np.roll shifts the corner list by one, so we get the vectors
    # corner0->corner1, corner1->corner2, corner2->corner3, corner3->corner0.
    sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    return float(np.mean(sides))


# =============================================================================
# Tracking a whole video file
# =============================================================================
def track_video(video_path: str,
                marker_id: int = config.MARKER_ID,
                progress_callback: Optional[Callable[[int, int], None]] = None
                ) -> VideoTrack:
    """
    Run the marker detection on every frame of a video file.

    Parameters
    ----------
    video_path : str
        Path to the video (mp4, avi, mov, ... everything OpenCV can read).
    marker_id : int
        ID of the ArUco marker on the sled.
    progress_callback : function(current_frame, total_frames), optional
        Called every few frames so that the GUI can show a progress bar.

    Returns
    -------
    VideoTrack with raw AND processed signals (process_track is called here).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    # Meta data of the video. The frame rate is essential: it defines the
    # time axis of the video signal (t = frame_index / fps).
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames_header = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not fps or fps <= 0 or np.isnan(fps):
        cap.release()
        raise RuntimeError("The video does not contain a valid frame rate (FPS).")

    detector = create_aruco_detector()

    centers, all_corners, sides = [], [], []
    frame_index = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:          # end of the video (or read error)
                break

            center, pts = detect_marker(frame, detector, marker_id)
            if center is None:
                centers.append((np.nan, np.nan))
                all_corners.append(None)
                sides.append(np.nan)
            else:
                centers.append((center[0], center[1]))
                all_corners.append(pts)
                sides.append(marker_side_length_px(pts))

            frame_index += 1
            if progress_callback is not None and frame_index % 10 == 0:
                progress_callback(frame_index, max(n_frames_header, frame_index))
    finally:
        # Always release the file, even if an error occurred (as in the notebook).
        cap.release()

    n_frames = frame_index
    if n_frames == 0:
        raise RuntimeError("The video does not contain any readable frame.")

    centers = np.asarray(centers, dtype=float)
    track = VideoTrack(
        video_path=video_path,
        fps=float(fps),
        n_frames=n_frames,
        width=width,
        height=height,
        t=np.arange(n_frames) / fps,
        x_px=centers[:, 0],
        y_px=centers[:, 1],
        side_px=np.asarray(sides, dtype=float),
        corners=all_corners,
    )
    if progress_callback is not None:
        progress_callback(n_frames, n_frames)

    if not np.any(track.detected):
        raise RuntimeError(
            f"Marker ID {marker_id} was not found in any frame.\n"
            "Check the lighting, focus, marker size and the ArUco dictionary.")

    process_track(track)
    return track


# =============================================================================
# Post-processing: gaps, scaling, smoothing, derivatives
# =============================================================================
def fill_short_gaps(values: np.ndarray, max_gap: int) -> np.ndarray:
    """
    Fill gaps of at most ``max_gap`` consecutive NaN samples by linear
    interpolation. Longer gaps (and gaps at the start/end) stay NaN, because
    interpolating over a long time would invent data.
    """
    out = values.copy()
    isnan = np.isnan(out)
    if not isnan.any() or isnan.all():
        return out

    idx = np.arange(len(out))
    i = 0
    while i < len(out):
        if isnan[i]:
            start = i
            while i < len(out) and isnan[i]:
                i += 1
            end = i  # first valid index after the gap (or len)
            gap_len = end - start
            # Only fill if there is a valid sample on both sides.
            if start > 0 and end < len(out) and gap_len <= max_gap:
                out[start:end] = np.interp(idx[start:end],
                                           [start - 1, end],
                                           [out[start - 1], out[end]])
        else:
            i += 1
    return out


def _valid_segments(values: np.ndarray):
    """Yield (start, end) index pairs of consecutive non-NaN samples."""
    valid = ~np.isnan(values)
    i = 0
    n = len(values)
    while i < n:
        if valid[i]:
            start = i
            while i < n and valid[i]:
                i += 1
            yield start, i
        else:
            i += 1


def savgol_segments(values: np.ndarray, window: int, polyorder: int,
                    deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    """
    Savitzky-Golay filter applied separately to each NaN-free segment.

    A Savitzky-Golay filter fits a small polynomial to a moving window. This
    smooths the signal AND can return the derivative of that polynomial
    (deriv=1 -> velocity, deriv=2 -> acceleration). This is much less noisy
    than simply using np.diff twice on the raw positions.
    Segments that are shorter than the window stay NaN.
    """
    out = np.full_like(values, np.nan, dtype=float)
    for start, end in _valid_segments(values):
        if end - start >= window:
            out[start:end] = savgol_filter(values[start:end], window, polyorder,
                                           deriv=deriv, delta=delta)
    return out


def process_track(track: VideoTrack) -> None:
    """
    Convert the raw pixel track into smoothed displacement, velocity and
    acceleration in metres (results are written into ``track``).
    """
    # --- 1. Fill short detection gaps ---------------------------------------
    x_px = fill_short_gaps(track.x_px, config.VIDEO_MAX_GAP_FRAMES)
    y_px = fill_short_gaps(track.y_px, config.VIDEO_MAX_GAP_FRAMES)

    # --- 2. Pixel -> metre scale --------------------------------------------
    # We know how big the printed marker is (MARKER_LENGTH_M) and we measure
    # how many pixels its side has in the image. The median over all frames is
    # robust against single bad detections.
    # NOTE: this assumes the camera looks perpendicular onto the plane of
    # motion (side view) and the marker stays at roughly the same distance.
    median_side_px = np.nanmedian(track.side_px)
    track.metres_per_px = config.MARKER_LENGTH_M / median_side_px

    # --- 3. Direction of travel ----------------------------------------------
    # Pixel x grows to the right. If the sled moves to the left in the image
    # we flip the sign so that "forward" is always positive.
    if config.VIDEO_FORWARD_DIRECTION == "right":
        track.forward_sign = 1
    elif config.VIDEO_FORWARD_DIRECTION == "left":
        track.forward_sign = -1
    else:  # "auto": compare first and last valid position
        valid = np.where(~np.isnan(x_px))[0]
        net = x_px[valid[-1]] - x_px[valid[0]]
        track.forward_sign = 1 if net >= 0 else -1

    # --- 4. Displacement in metres relative to the first valid position ------
    first = np.where(~np.isnan(x_px))[0][0]
    x_rel = (x_px - x_px[first]) * track.metres_per_px * track.forward_sign
    # Image y grows DOWNWARDS -> minus sign so that "up" is positive.
    y_rel = -(y_px - y_px[first]) * track.metres_per_px

    # --- 5. Smoothing and derivatives (Savitzky-Golay) -----------------------
    window = int(round(config.VIDEO_SMOOTHING_WINDOW_S * track.fps))
    window = max(window, config.VIDEO_SMOOTHING_POLYORDER + 2)
    if window % 2 == 0:          # the window length must be odd
        window += 1
    dt = 1.0 / track.fps
    p = config.VIDEO_SMOOTHING_POLYORDER

    track.x_m = savgol_segments(x_rel, window, p, deriv=0)
    track.y_m = savgol_segments(y_rel, window, p, deriv=0)
    track.vx = savgol_segments(x_rel, window, p, deriv=1, delta=dt)
    track.ax = savgol_segments(x_rel, window, p, deriv=2, delta=dt)


# =============================================================================
# Reading single frames for the GUI preview
# =============================================================================
class VideoFrameReader:
    """
    Small helper that keeps a video file open and returns single frames by
    index. Used by the GUI to show the frame that belongs to the slider
    position.
    """

    def __init__(self, video_path: str):
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")
        self._next_index = 0   # index of the frame that cap.read() returns next

    def get(self, index: int) -> Optional[np.ndarray]:
        # Jumping (seeking) is slow for compressed videos. When the user just
        # moves one frame forward we simply read the next frame instead.
        if index != self._next_index:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ret, frame = self.cap.read()
        self._next_index = index + 1
        return frame if ret else None

    def release(self) -> None:
        self.cap.release()


def draw_overlay(frame: np.ndarray, track: VideoTrack, index: int,
                 text: str = "") -> np.ndarray:
    """
    Draw the detected marker, its centre and the trajectory on a frame
    (similar to cv2.aruco.drawDetectedMarkers in the notebook).
    """
    out = frame.copy()

    # Trajectory of the marker centre (all detected frames up to now).
    pts = np.column_stack([track.x_px[:index + 1], track.y_px[:index + 1]])
    pts = pts[~np.isnan(pts).any(axis=1)].astype(np.int32)
    if len(pts) > 1:
        cv2.polylines(out, [pts.reshape(-1, 1, 2)], False, (255, 160, 0), 2)

    corners = track.corners[index] if 0 <= index < len(track.corners) else None
    if corners is not None:
        cv2.polylines(out, [corners.astype(np.int32).reshape(-1, 1, 2)], True,
                      (0, 255, 0), 2)
        cx, cy = corners.mean(axis=0).astype(int)
        cv2.circle(out, (int(cx), int(cy)), 5, (0, 0, 255), -1)
    else:
        cv2.putText(out, "Marker not found", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2)

    if text:
        cv2.putText(out, text, (20, out.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
    return out
