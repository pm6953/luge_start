"""
event_detection.py
==================

Detect the "maximum extension" event in BOTH measurement systems.
This event is used as the common reference point to synchronise them.

What is the maximum extension?
------------------------------
During the luge start the athlete holds the start handles and rocks the sled
back and forth. In the last backward swing the arms are fully extended and the
sled is at its REARMOST position. From there the athlete pulls the sled
forward explosively.

    position  x(t):  ~~~\/~~\/~~~\___/''''''''   (forward = up)
                                  ^
                          maximum extension = minimum of x(t)

At this moment
    * the position x has its minimum           (seen by the CAMERA)
    * the velocity crosses zero (- to +)        (IMU: integrated acceleration)
    * the forward acceleration is large and
      rises to its maximum (the pull)           (IMU)

Video:  we search the minimum of x(t) BEFORE the highest forward velocity
        (the highest velocity is clearly after the pull).
IMU:    we search the main acceleration peak (the pull), integrate the
        acceleration to a velocity and take the last zero crossing of the
        velocity from negative to positive BEFORE that peak.
        If no zero crossing is found (e.g. strong drift), we fall back to the
        acceleration peak itself and report this in ``method``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .imu_processing import ImuData, forward_acceleration, forward_velocity
from .video_tracking import VideoTrack


@dataclass
class VideoEvent:
    t: float            # event time on the VIDEO clock [s]
    frame_index: int    # frame in which the event happens
    x_m: float          # forward displacement at the event [m]
    t_pull: float       # time of the maximum forward velocity (for information)


@dataclass
class ImuEvent:
    t: float            # event time on the IMU clock [s]
    t_peak: float       # time of the main forward acceleration peak [s]
    a_peak: float       # value of that peak [m/s^2]
    method: str         # "velocity zero crossing" or "acceleration peak (fallback)"


# =============================================================================
# Video
# =============================================================================
def detect_video_max_extension(track: VideoTrack) -> VideoEvent:
    """Find the rearmost position of the sled before the main pull."""
    if track.x_m is None or np.all(np.isnan(track.x_m)):
        raise ValueError("The video track contains no valid positions.")

    # 1) The pull is where the forward velocity is maximal.
    #    (nanargmax ignores frames without detection)
    if track.vx is not None and not np.all(np.isnan(track.vx)):
        i_pull = int(np.nanargmax(track.vx))
    else:
        i_pull = len(track.x_m) - 1

    # 2) Maximum extension = minimum position BEFORE the pull.
    x_before = track.x_m[: i_pull + 1]
    if np.all(np.isnan(x_before)):
        x_before = track.x_m
    i_ext = int(np.nanargmin(x_before))

    return VideoEvent(t=float(track.t[i_ext]), frame_index=i_ext,
                      x_m=float(track.x_m[i_ext]), t_pull=float(track.t[i_pull]))


# =============================================================================
# IMU
# =============================================================================
def detect_imu_max_extension(imu: ImuData,
                             axis: str = config.IMU_FORWARD_AXIS,
                             sign: int = config.IMU_FORWARD_SIGN) -> ImuEvent:
    """Find the moment of maximum extension in the IMU signal."""
    a = forward_acceleration(imu, axis, sign)
    v = forward_velocity(imu, axis, sign)
    t = imu.t

    # 1) Main pull = global maximum of the forward acceleration.
    i_peak = int(np.argmax(a))

    # 2) Zero crossings of the velocity from negative to positive
    #    (= the sled stops moving backwards and starts moving forwards)
    #    that lie in a limited window before the peak.
    window_start = t[i_peak] - config.IMU_EVENT_MAX_BEFORE_PEAK_S
    crossings = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
    crossings = crossings[(crossings <= i_peak) & (t[crossings] >= window_start)]

    if len(crossings) > 0:
        i = int(crossings[-1])   # the LAST crossing before the pull
        # Linear interpolation between sample i and i+1 for sub-sample accuracy
        frac = -v[i] / (v[i + 1] - v[i])
        t_event = float(t[i] + frac * (t[i + 1] - t[i]))
        method = "velocity zero crossing"
    else:
        t_event = float(t[i_peak])
        method = "acceleration peak (fallback)"

    return ImuEvent(t=t_event, t_peak=float(t[i_peak]), a_peak=float(a[i_peak]),
                    method=method)
