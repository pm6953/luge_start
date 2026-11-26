"""
analysis.py                       Owner: Pia
===========

Key figures of one luge start, shown in the "Analysis" tab of the GUI.
Only READS the synchronized measurement (models.py), changes nothing.
No Tkinter here.

Data that is used:
    video   marker position x [m] (from Ines' tracking). x = 0 is the start
            position (sled at rest at the beginning of the video), forward
            is positive, the rearmost point is negative.
    IMU     forward acceleration [m/s^2] (from Julius' filtered CSV).
    sync    common time axis, t = 0 = maximum extension (from Ines' synchronization).

What is computed:
    velocity (video)       time derivative of the smoothed position x
                           -> the main result, plotted over time
    velocity (IMU)         forward acceleration integrated from t = 0 on,
                           starting with v = 0 (sled stands still at the
                           maximum extension). Only for comparison: it is only
                           right if t = 0 really is the rearmost point, and it
                           drifts with time, so it is shown for 2 s only.
    passage of x = 0       first moment after t = 0 where the sled is back at
                           its start position (x crosses 0 forwards), and the
                           velocity at that moment. If the marker is not
                           visible at that moment, no value is given.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from . import config
from .event_detection.imu import forward_acceleration

VIDEO_SMOOTH_S = 0.10      # moving average on x before differentiating [s]
IMU_VELOCITY_S = 2.0       # IMU velocity is shown from t = 0 up to this time [s]
SEARCH_AFTER_S = 4.0       # max velocity and x = 0 passage are searched in 0 ... this [s]
PLOT_RANGE_S = (-3.0, 4.0) # time range shown in the Analysis plots [s]


@dataclass
class StartAnalysis:
    """Results of analyze_start(). NaN = could not be determined."""
    offset: float               # clock offset IMU - video [s]
    x_extension: float          # position at max extension (t = 0) [m]
    peak_acc: float             # highest forward acceleration (IMU) after t = -1 s [m/s^2]
    t_peak_acc: float           # ... at this time [s]
    v_max_video: float          # highest velocity after t = 0 (video) [m/s]
    t_v_max_video: float        # ... at this time [s]
    t_zero_pass: float          # sled back at the start position x = 0 [s]
    zero_pass_in_gap: bool      # True: x = 0 was passed while the marker was not visible
    v_zero_pass_video: float    # velocity at x = 0 passage (video) [m/s]
    v_zero_pass_imu: float      # velocity at x = 0 passage (IMU, integrated) [m/s]
    # curves for the plots (synchronized time axis)
    t_imu: np.ndarray
    a_forward: np.ndarray       # forward acceleration [m/s^2]
    v_imu: np.ndarray           # IMU velocity [m/s], NaN outside 0 ... IMU_VELOCITY_S
    t_video: np.ndarray
    x_video: np.ndarray         # position [m]
    v_video: np.ndarray         # video velocity [m/s], NaN where the marker is missing


def imu_forward_acceleration(imu):
    """Forward acceleration [m/s^2] with the offset of the rest phase removed
    (the same calculation as for the synchronization: forward_acceleration in event_detection/imu.py)."""
    return forward_acceleration({"t": imu.t, "ax": imu.acc[:, 0], "ay": imu.acc[:, 1], "az": imu.acc[:, 2]})


def video_velocity(video):
    """Forward velocity [m/s] from the marker position x (NaN where x is missing)."""
    fps = video.fps if np.isfinite(video.fps) and video.fps > 0 else 1 / np.median(np.diff(video.t))
    window = max(1, int(round(VIDEO_SMOOTH_S * fps)))
    x_smooth = pd.Series(video.x).rolling(window, center=True, min_periods=window).mean()
    return np.gradient(x_smooth.to_numpy(), video.t)


def _value_at(t, values, t_query):
    """Linear interpolation between the two neighbouring samples (NaN if one is NaN)."""
    if not np.isfinite(t_query) or len(t) < 2 or t_query < t[0] or t_query > t[-1]:
        return float("nan")
    i = int(np.clip(np.searchsorted(t, t_query), 1, len(t) - 1))
    w = (t_query - t[i - 1]) / (t[i] - t[i - 1])
    return float((1 - w) * values[i - 1] + w * values[i])   # NaN stays NaN


def find_zero_passage(t, x):
    """
    First moment after t = 0 where x crosses 0 forwards.
    Returns (time, in_gap). in_gap = True if the marker was not visible
    right at the crossing (the time is then only estimated).
    """
    valid = np.flatnonzero(np.isfinite(x) & (t >= 0) & (t <= SEARCH_AFTER_S))
    for j, i in zip(valid[:-1], valid[1:]):
        if x[j] < 0 <= x[i]:
            t_cross = t[j] + (0 - x[j]) / (x[i] - x[j]) * (t[i] - t[j])
            return float(t_cross), bool(i - j > 1)
    return float("nan"), False


def analyze_start(measurement):
    """SynchronizedMeasurement -> StartAnalysis."""
    nan = float("nan")

    # ---- video: position and velocity ----------------------------------------
    t_video = measurement.video_t_sync
    x = measurement.video.x
    v_video = video_velocity(measurement.video)
    x_extension = _value_at(t_video, x, 0.0)

    search = (t_video >= 0) & (t_video <= SEARCH_AFTER_S) & np.isfinite(v_video)
    v_max_video = t_v_max_video = nan
    if search.any():
        i_max = np.flatnonzero(search)[np.argmax(v_video[search])]
        v_max_video, t_v_max_video = float(v_video[i_max]), float(t_video[i_max])

    t_zero_pass, zero_pass_in_gap = find_zero_passage(t_video, x)
    v_zero_pass_video = nan if zero_pass_in_gap else _value_at(t_video, v_video, t_zero_pass)

    # ---- IMU: acceleration and velocity --------------------------------------
    t_imu = measurement.imu_t_sync
    a_fwd = imu_forward_acceleration(measurement.imu)

    peak_acc = t_peak_acc = nan
    near = (t_imu >= -1.0) & (t_imu <= SEARCH_AFTER_S)
    if near.any():
        i_peak = np.flatnonzero(near)[np.argmax(a_fwd[near])]
        peak_acc, t_peak_acc = float(a_fwd[i_peak]), float(t_imu[i_peak])

    v_imu = np.full(len(t_imu), nan)
    from_zero = np.flatnonzero((t_imu >= 0) & (t_imu <= IMU_VELOCITY_S))
    if len(from_zero) > 1:
        i0, i1 = from_zero[0], from_zero[-1] + 1
        v_imu[i0:i1] = cumulative_trapezoid(a_fwd[i0:i1], t_imu[i0:i1], initial=0)
    v_zero_pass_imu = _value_at(t_imu, v_imu, t_zero_pass)

    return StartAnalysis(
        offset=float(measurement.offset), x_extension=x_extension,
        peak_acc=peak_acc, t_peak_acc=t_peak_acc,
        v_max_video=v_max_video, t_v_max_video=t_v_max_video,
        t_zero_pass=t_zero_pass, zero_pass_in_gap=zero_pass_in_gap,
        v_zero_pass_video=v_zero_pass_video, v_zero_pass_imu=v_zero_pass_imu,
        t_imu=t_imu, a_forward=a_fwd, v_imu=v_imu,
        t_video=t_video, x_video=x, v_video=v_video)


def key_figures(result):
    """
    The key figures as rows (quantity, value, unit, source) - used for the table
    in the GUI, analysis_results.csv and the PDF report. value = NaN: no data.
    """
    hidden = " (estimated, marker hidden)" if result.zero_pass_in_gap else ""
    return [
        ("Velocity at x = 0 passage", result.v_zero_pass_video, "m/s", "video"),
        ("Velocity at x = 0 passage", result.v_zero_pass_imu, "m/s", "IMU"),
        ("Time of x = 0 passage" + hidden, result.t_zero_pass, "s", "video"),
        ("Max velocity after t = 0", result.v_max_video, "m/s", "video"),
        ("Time of max velocity", result.t_v_max_video, "s", "video"),
        ("Position at max extension", result.x_extension, "m", "video"),
        ("Peak forward acceleration", result.peak_acc, "m/s²", "IMU"),
        ("Time of peak acceleration", result.t_peak_acc, "s", "IMU"),
        ("Clock offset IMU − video", result.offset, "s", "sync"),
    ]


def format_value(value, unit):
    """Text for a key figure: '–' for no data, velocities also in km/h."""
    if value is None or not np.isfinite(value):
        return "–"
    if unit == "m/s":
        return f"{value:.2f}  ({value * 3.6:.1f} km/h)"
    return f"{value:.3f}" if unit == "s" else f"{value:.2f}"
