"""
analysis.py - computes the key figures of a start (maximum forward acceleration, velocities,
acceleration phase, timing, compression). The maximum forward acceleration comes from
event_detection/imu.py: the value from max_forward_acceleration, its time from detect_imu_peak.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..event_detection.imu import (detect_imu_peak, forward_acceleration, forward_velocity,
                                   max_forward_acceleration)

VIDEO_SMOOTH_S = 0.10      # moving average on x before differentiating [s]
IMU_VELOCITY_S = 2.0       # IMU velocity (forward_velocity) is used from t = 0 up to this time [s]
SEARCH_AFTER_S = 4.0       # a_x peak and x = 0 passage are searched until this time [s]
PLOT_RANGE_S = (-3.0, 4.0) # time range shown in the Analysis plots [s]
# The sled cannot jump: a marker position that moves faster than this from one frame to
# the next is a tracking error (e.g. marker A and B mixed up) [m/s]
JUMP_SPEED_MS = 8.0
# Start of the pull: a_x must be above this value [m/s²]. No extra smoothing, because a_x is
# already low-pass filtered when the IMU file is loaded (imu_processing.filter_imu_csv, 5 Hz).
PULL_START_THRESHOLD_MS2 = 0.2
# Velocity key figures: IMU velocity at these times after t₀ [s]
VELOCITY_AFTER_T0_S = (0.5, 1.0)
# The only key figure that is also shown in km/h (see format_value)
MAX_VELOCITY_QUANTITY = "Max velocity (end of the acceleration phase)"
# Name of the max forward acceleration row (highlighted in the Comparison tab)
MAX_ACC_QUANTITY = "Maximum forward acceleration"


@dataclass
class StartAnalysis:
    """Results of analyze_start(). NaN = could not be determined. Times on the synchronized axis."""
    tracking_jumps: list        # times [s] where the video position jumps (tracking error)
    # ---- x = 0 passage (only for the plots)
    t_zero_pass: float          # sled back at the start position x = 0 [s] (= time from t₀)
    v_zero_pass_imu: float      # velocity at x = 0 passage (IMU, forward_velocity) [m/s]
    # ---- acceleration phase (t₀ until a_x < 0)
    t_acc_end: float            # end of the acceleration phase [s] (= its duration)
    v_acc_end_imu: float        # velocity at the end of the acceleration phase (IMU) [m/s]
    mean_acc: float             # mean acceleration of the phase = (v_acc_end_imu - v(t₀)) / t_acc_end [m/s²]
    v_after_t0_imu: list        # IMU velocity at VELOCITY_AFTER_T0_S after t₀ [m/s] (NaN = no data)
    t_pull_start: float         # start of the pull relative to t₀ [s], negative = before t₀
    # ---- maximum forward acceleration (event_detection/imu.py: value max_forward_acceleration,
    #      time detect_imu_peak)
    t_max_acc: float            # time of the maximum [s] (synchronized axis)
    max_acc: float              # maximum forward acceleration [m/s²]
    # ---- compression (at t₀)
    x_extension: float          # position at max extension (t = 0) [m], negative = behind the start
    # ---- curves for the plots (synchronized time axis)
    t_imu: np.ndarray
    a_forward: np.ndarray       # forward acceleration [m/s²]
    v_imu: np.ndarray           # IMU velocity [m/s], NaN outside 0 ... IMU_VELOCITY_S
    t_video: np.ndarray
    x_video: np.ndarray         # position [m]
    v_video: np.ndarray         # video velocity [m/s], NaN where the marker is missing


def _imu_dict(imu):
    """ImuData -> the dictionary {"t", "ax", "ay", "az"} that event_detection/imu.py works with.

    Used for a_fwd, the time and the value of the maximum, so all three see the same data.
    """
    return {"t": imu.t, "ax": imu.acc[:, 0], "ay": imu.acc[:, 1], "az": imu.acc[:, 2]}


def imu_forward_acceleration(imu):
    """Forward acceleration [m/s²] with the offset of the rest phase removed
    (the same calculation as for the synchronization: forward_acceleration in event_detection/imu.py)."""
    return forward_acceleration(_imu_dict(imu))


def _fps(video):
    """Frame rate of the video; if it is not valid, computed from the time axis."""
    return video.fps if np.isfinite(video.fps) and video.fps > 0 else 1 / np.median(np.diff(video.t))


def _smooth_x(video):
    """Position x with a moving average over VIDEO_SMOOTH_S (NaN where x is missing)."""
    window = max(1, int(round(VIDEO_SMOOTH_S * _fps(video))))
    # min_periods=window: a value next to a gap stays NaN instead of being averaged over fewer frames
    return pd.Series(video.x).rolling(window, center=True, min_periods=window).mean().to_numpy()


def _value_at(t, values, t_query):
    """Linear interpolation between the two neighbouring samples (NaN if one is NaN).

    Returns NaN as well if t_query is NaN or outside the time axis t.
    """
    if not np.isfinite(t_query) or len(t) < 2 or t_query < t[0] or t_query > t[-1]:
        return float("nan")
    i = int(np.clip(np.searchsorted(t, t_query), 1, len(t) - 1))   # first sample after t_query
    w = (t_query - t[i - 1]) / (t[i] - t[i - 1])                   # weight 0 ... 1
    return float((1 - w) * values[i - 1] + w * values[i])   # NaN stays NaN


def find_tracking_jumps(video):
    """
    Indices i where the marker position jumps between frame i and the next frame with a
    position (faster than JUMP_SPEED_MS). Also across short gaps (up to 0.3 s) without marker.
    """
    valid = np.flatnonzero(np.isfinite(video.x) & np.isfinite(video.y))
    if len(valid) < 2:
        return np.array([], dtype=int)
    dt = np.diff(video.t[valid])
    step = np.hypot(np.diff(video.x[valid]), np.diff(video.y[valid]))
    jump = (dt <= 0.3) & (step > JUMP_SPEED_MS * np.maximum(dt, 1 / _fps(video)))
    return valid[:-1][jump]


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
            return float(t_cross), bool(i - j > 1)      # i - j > 1: frames in between were missing
    return float("nan"), False


def find_acceleration_end(t, a, i_peak):
    """First moment after the peak where the forward acceleration falls below 0 [s] (NaN if never).

    The exact time is interpolated linearly between the last sample >= 0 and the first < 0.
    """
    for i in range(i_peak, len(a) - 1):
        if a[i] >= 0 > a[i + 1]:
            return float(t[i] + a[i] / (a[i] - a[i + 1]) * (t[i + 1] - t[i]))
    return float("nan")


def find_pull_start(t, a, threshold=PULL_START_THRESHOLD_MS2):
    """Start of the pull [s]: begin of the connected part with a > threshold that contains t = 0 (t₀).

    t  synchronized time [s] (t₀ = 0), a  forward acceleration [m/s²].
    Negative = the pull starts before t₀. NaN if a is not above the threshold at t₀, or if the
    part already starts at the beginning of the recording (no real start found).
    The exact time is interpolated linearly between the last sample <= threshold and the first above.
    """
    i = int(np.searchsorted(t, 0.0))                 # first sample at or after t₀
    if i >= len(a) or not a[i] > threshold:
        return float("nan")
    while i > 0 and a[i - 1] > threshold:            # walk back to the start of this part
        i -= 1
    if i == 0:
        return float("nan")
    return float(t[i - 1] + (threshold - a[i - 1]) / (a[i] - a[i - 1]) * (t[i] - t[i - 1]))


def analyze_start(measurement):
    """SynchronizedMeasurement -> StartAnalysis (all key figures and the curves for the plots)."""
    nan = float("nan")

    # ---- video: position and velocity ----------------------------------------
    t_video = measurement.video_t_sync
    x = measurement.video.x
    x_smooth = _smooth_x(measurement.video)
    v_video = np.gradient(x_smooth, measurement.video.t)
    # A tracking jump would give a huge, wrong velocity -> no velocity around a jump
    jumps = find_tracking_jumps(measurement.video)
    window = max(1, int(round(VIDEO_SMOOTH_S * _fps(measurement.video))))
    for i in jumps:
        v_video[max(0, i - window):i + window + 2] = nan
    # depth of the max extension: x at t₀ relative to the start position x = 0
    x_extension = _value_at(t_video, x, 0.0)

    t_zero_pass, _ = find_zero_passage(t_video, x)

    # ---- IMU: acceleration and velocity --------------------------------------
    t_imu = measurement.imu_t_sync
    a_fwd = imu_forward_acceleration(measurement.imu)

    # peak of a_x: the end of the acceleration phase is searched after it
    i_peak = None
    near = (t_imu >= -1.0) & (t_imu <= SEARCH_AFTER_S)
    if near.any():
        i_peak = int(np.flatnonzero(near)[np.argmax(a_fwd[near])])

    # IMU velocity: forward_velocity of event_detection/imu.py (Julius), taken unchanged.
    # Shown only from t₀ until IMU_VELOCITY_S, NaN elsewhere. It is NOT set to 0 at t₀:
    # its value there is whatever forward_velocity gives (about -0.1 ... -0.2 m/s in test_7 - test_11).
    v_forward = forward_velocity(_imu_dict(measurement.imu))     # whole recording [m/s]
    v_imu = np.full(len(t_imu), nan)
    from_zero = np.flatnonzero((t_imu >= 0) & (t_imu <= IMU_VELOCITY_S))
    if len(from_zero) > 1:
        i0, i1 = from_zero[0], from_zero[-1] + 1
        v_imu[i0:i1] = v_forward[i0:i1]
    v_zero_pass_imu = _value_at(t_imu, v_imu, t_zero_pass)

    # ---- acceleration phase: t₀ until a_x < 0 --------------------------------
    t_acc_end = find_acceleration_end(t_imu, a_fwd, i_peak) if i_peak is not None else nan
    if np.isfinite(t_acc_end) and t_acc_end <= 0:
        t_acc_end = nan          # the pull must come after t₀
    v_acc_end_imu = _value_at(t_imu, v_imu, t_acc_end)
    # mean acceleration of the phase [m/s²] = change of velocity / duration
    #     mean_acc = (v_acc_end_imu - v(t₀)) / t_acc_end      [m/s] / [s] = [m/s²]
    # v(t₀) = forward_velocity at t₀ (interpolated), it is not 0, so it must be subtracted
    v_t0 = _value_at(t_imu, v_forward, 0.0)
    mean_acc = (v_acc_end_imu - v_t0) / t_acc_end if np.isfinite(t_acc_end) else nan
    # NaN if the IMU velocity does not reach this time (recording too short or > IMU_VELOCITY_S)
    v_after_t0_imu = [_value_at(t_imu, v_imu, s) for s in VELOCITY_AFTER_T0_S]
    t_pull_start = find_pull_start(t_imu, a_fwd)

    # ---- maximum forward acceleration (whole recording), both from event_detection/imu.py:
    #      value = max_forward_acceleration, time = detect_imu_peak (same dictionary as a_fwd) ----
    imu_dict = _imu_dict(measurement.imu)
    t_max_acc = detect_imu_peak(imu_dict) - measurement.t_imu_event
    max_acc = max_forward_acceleration(imu_dict)

    return StartAnalysis(
        tracking_jumps=[float(t_video[i]) for i in jumps],
        t_zero_pass=t_zero_pass, v_zero_pass_imu=v_zero_pass_imu,
        t_acc_end=t_acc_end, v_acc_end_imu=v_acc_end_imu,
        mean_acc=mean_acc, v_after_t0_imu=v_after_t0_imu, t_pull_start=t_pull_start,
        t_max_acc=t_max_acc, max_acc=max_acc,
        x_extension=x_extension,
        t_imu=t_imu, a_forward=a_fwd, v_imu=v_imu,
        t_video=t_video, x_video=x, v_video=v_video)


def key_figure_groups(result):
    """
    The key figures in groups: [(group title, [(quantity, value, unit, source), ...]), ...]
    Used for the table in the GUI and the PDF report. value = NaN: no data.
    A warning group is added at the top if the video tracking jumps.
    """
    r = result
    groups = []
    if r.tracking_jumps:
        times = ", ".join(f"{t:.2f}" for t in r.tracking_jumps[:5])
        groups.append(("WARNING: data quality", [
            (f"Video position jumps at t = {times} s - marker mixed up? "
             "Video values may be wrong", float(len(r.tracking_jumps)), "", "video"),
        ]))
    # Only IMU velocities: the video loses the sled when it leaves the picture.
    # The velocity at the end of the acceleration phase IS the max velocity
    # (after that a_x < 0, the sled gets slower).
    velocity_rows = [(f"Velocity {s:.1f} s after t₀", v, "m/s", "IMU")
                     for s, v in zip(VELOCITY_AFTER_T0_S, r.v_after_t0_imu)]
    return groups + [
        ("Result of the start", [
            (MAX_ACC_QUANTITY, r.max_acc, "m/s²", "IMU"),
            (MAX_VELOCITY_QUANTITY, r.v_acc_end_imu, "m/s", "IMU"),
            *velocity_rows,
            ("Mean acceleration of the phase", r.mean_acc, "m/s²", "IMU"),
        ]),
        ("Timing", [
            ("Duration of the acceleration phase (t₀ until a_x < 0)", r.t_acc_end, "s", "IMU"),
            ("Start of the pull relative to t₀ (negative = before t₀)", r.t_pull_start, "s", "IMU"),
        ]),
        ("Compression (at t₀)", [
            ("Depth of the max extension (behind start)", -r.x_extension, "m", "video"),
        ]),
    ]


def format_value(value, unit, quantity=None):
    """Text for a key figure: '–' for no data, velocities also in km/h.

    quantity: name of the table row. If it is given, km/h is only added for
    MAX_VELOCITY_QUANTITY; other velocities are shown in m/s only.
    Number of decimals depends on the unit: counts 0, cm and °/s 1, s 3, everything else 2.
    """
    if value is None or not np.isfinite(value):
        return "–"
    if unit == "m/s" and quantity not in (None, MAX_VELOCITY_QUANTITY):
        return f"{value:.2f}"
    if unit == "m/s":
        return f"{value:.2f}  ({value * 3.6:.1f} km/h)"
    if unit == "":
        return f"{value:.0f}"
    if unit in ("cm", "°/s"):
        return f"{value:.1f}"
    return f"{value:.3f}" if unit == "s" else f"{value:.2f}"
