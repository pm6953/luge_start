"""
models.py - data types (ImuData, VideoTrack, SynchronizedMeasurement) that are passed between the modules.
"""

from dataclasses import dataclass

import numpy as np


def _as_float_array(name, value, shape_tail=()):
    """Convert a value to a float numpy array and check its shape.

    shape_tail = ()   -> the array must have shape (N,)    (one value per sample)
    shape_tail = (3,) -> the array must have shape (N, 3)  (x, y, z per sample)
    Raises ValueError with the name of the field if the shape is wrong.
    """
    array = np.asarray(value, dtype=float)
    # number of dimensions and all sizes except the first (N) must match
    if array.ndim != 1 + len(shape_tail) or array.shape[1:] != shape_tail:
        expected = "(N,)" if not shape_tail else f"(N, {', '.join(map(str, shape_tail))})"
        raise ValueError(f"'{name}' must have shape {expected}, got {array.shape}.")
    return array


@dataclass
class ImuData:
    """IMU recording on the IMU's own clock (one row per sample)."""
    t: np.ndarray      # time [s], shape (N,), starts at 0
    acc: np.ndarray    # acceleration a_x, a_y, a_z [m/s^2], shape (N, 3)
    gyro: np.ndarray   # angular velocity w_x, w_y, w_z [°/s] (Xsens DOT export unit), shape (N, 3)

    def __post_init__(self):
        """Runs automatically after __init__: convert to float arrays and check the shapes."""
        self.t = _as_float_array("t", self.t)
        self.acc = _as_float_array("acc", self.acc, (3,))
        self.gyro = _as_float_array("gyro", self.gyro, (3,))
        # every time stamp needs exactly one acceleration and one angular velocity row
        if not len(self.t) == len(self.acc) == len(self.gyro):
            raise ValueError("ImuData: t, acc and gyro must have the same length.")


@dataclass
class VideoTrack:
    """Sled position from the camera on the video's own clock (one entry per frame)."""
    t: np.ndarray      # time of each frame [s], shape (N,), starts at 0
    x: np.ndarray      # forward displacement [m], shape (N,), NaN where the marker is missing
    y: np.ndarray      # vertical displacement [m] (up = positive), shape (N,), NaN where missing
    fps: float         # frame rate [frames/s]

    def __post_init__(self):
        """Runs automatically after __init__: convert to float arrays and check the lengths."""
        self.t = _as_float_array("t", self.t)
        self.x = _as_float_array("x", self.x)
        self.y = _as_float_array("y", self.y)
        self.fps = float(self.fps)
        # every frame needs exactly one x and one y value (NaN is allowed)
        if not len(self.t) == len(self.x) == len(self.y):
            raise ValueError("VideoTrack: t, x and y must have the same length.")


@dataclass
class SynchronizedMeasurement:
    """
    Video and IMU of the same start, plus the moment of the maximum extension
    on each clock. The common time axis is  t_sync = t - event time,
    so the maximum extension is at t_sync = 0 for both signals.
    The original time axes are not changed; the synchronized ones are computed
    on demand by the properties below.
    """
    video: VideoTrack
    imu: ImuData
    t_video_event: float   # maximum extension on the video clock [s]
    t_imu_event: float     # maximum extension on the IMU clock [s]

    @property
    def video_t_sync(self):
        """Video time on the common time axis [s] (0 = maximum extension)."""
        return self.video.t - self.t_video_event

    @property
    def imu_t_sync(self):
        """IMU time on the common time axis [s] (0 = maximum extension)."""
        return self.imu.t - self.t_imu_event

    @property
    def offset(self):
        """Offset between the clocks [s]:  t_imu = t_video + offset."""
        return self.t_imu_event - self.t_video_event
