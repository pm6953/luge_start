"""
analysis.py                       Owner: Pia
===========

Key figures of one luge start for the coach, shown in the "Analysis" tab of
the GUI and in report.pdf.
Only READS the synchronized measurement (models.py), changes nothing.
No Tkinter here.

WHAT WE CAN MEASURE
    We only have sensors ON THE SLED: two ArUco markers (video) and one IMU.
    We do NOT see the start handles or the hands, so the moment of letting go
    cannot be detected directly. Instead we use what the sled itself shows:

        t = 0 (t₀)           maximum extension = rearmost point (from the synchronization)
        acceleration phase   from t₀ until the forward acceleration a_x falls below 0
                             again: after that nobody pushes / pulls the sled any more
                             (only friction slows it down). This is the end of the
                             pull as seen by the sled - NOT the moment the hands let go.

Data that is used:
    video   marker position x [m] (Ines). x = 0 is the start position (sled at
            rest at the beginning of the video), forward is positive.
    IMU     forward acceleration a_x [m/s²] with the rest offset removed (Julius),
            angular velocity ω_y [°/s] (pitch: IMU y axis points to the left).
    sync    common time axis, t = 0 = maximum extension (Ines).

Velocities:
    video   time derivative of the smoothed position x. The most reliable value,
            but only while the marker is in the picture.
    IMU     forward acceleration integrated from t = 0 on with v = 0 (the sled
            stands still at the rearmost point). Drifts with time, so it is only
            used for IMU_VELOCITY_S seconds - long enough for the pull.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import find_peaks

from ..event_detection.imu import forward_acceleration

VIDEO_SMOOTH_S = 0.10      # moving average on x before differentiating [s]
IMU_VELOCITY_S = 2.0       # IMU velocity is computed from t = 0 up to this time [s]
SEARCH_AFTER_S = 4.0       # max velocity and x = 0 passage are searched in 0 ... this [s]
PLOT_RANGE_S = (-3.0, 4.0) # time range shown in the Analysis plots [s]
SWING_MIN_DEPTH_M = 0.05   # a backward swing counts if it is at least this deep [m]
EDGE_FRAMES = 3            # v_max this close to the last visible frame -> "marker lost"
# The sled cannot jump: a marker position that moves faster than this from one frame to
# the next is a tracking error (e.g. marker A and B mixed up) [m/s]
JUMP_SPEED_MS = 8.0


@dataclass
class StartAnalysis:
    """Results of analyze_start(). NaN = could not be determined. Times on the synchronized axis."""
    offset: float               # clock offset IMU - video [s]
    tracking_jumps: list        # times [s] where the video position jumps (tracking error)
    # ---- result of the start
    v_max_video: float          # highest velocity after t = 0 (video) [m/s]
    t_v_max_video: float        # ... at this time [s]
    v_max_at_edge: bool         # True: marker lost right after it -> the real maximum may be higher
    t_zero_pass: float          # sled back at the start position x = 0 [s] (= time from t₀)
    zero_pass_in_gap: bool      # True: x = 0 was passed while the marker was not visible
    v_zero_pass_video: float    # velocity at x = 0 passage (video) [m/s]
    v_zero_pass_imu: float      # velocity at x = 0 passage (IMU, integrated) [m/s]
    # ---- acceleration phase (t₀ until a_x < 0)
    peak_acc: float             # highest forward acceleration (IMU) after t = -1 s [m/s²]
    t_peak_acc: float           # ... at this time [s] (= time from t₀)
    t_acc_end: float            # end of the acceleration phase [s] (= its duration)
    v_acc_end_imu: float        # velocity at the end of the acceleration phase (IMU) [m/s]
    v_acc_end_video: float      # ... (video, NaN if the marker is not visible) [m/s]
    acc_distance: float         # distance covered in the acceleration phase [m]
    acc_distance_source: str    # "video" or "IMU"
    # ---- compression (before t₀)
    x_extension: float          # position at max extension (t = 0) [m], negative = behind the start
    n_swings: float             # number of backward swings incl. the one at t₀
    x_forward_swing: float      # furthest forward position before t₀ [m]
    swing_period: float         # mean time between two backward swings [s]
    # ---- steadiness of the sled during the acceleration phase
    y_range_cm: float           # vertical movement (max - min of y) [cm]
    pitch_rate_max: float       # biggest |ω_y| [°/s]
    # ---- curves for the plots (synchronized time axis)
    t_imu: np.ndarray
    a_forward: np.ndarray       # forward acceleration [m/s²]
    v_imu: np.ndarray           # IMU velocity [m/s], NaN outside 0 ... IMU_VELOCITY_S
    t_video: np.ndarray
    x_video: np.ndarray         # position [m]
    v_video: np.ndarray         # video velocity [m/s], NaN where the marker is missing


def imu_forward_acceleration(imu):
    """Forward acceleration [m/s²] with the offset of the rest phase removed
    (the same calculation as for the synchronization: forward_acceleration in event_detection/imu.py)."""
    return forward_acceleration({"t": imu.t, "ax": imu.acc[:, 0], "ay": imu.acc[:, 1], "az": imu.acc[:, 2]})


def _fps(video):
    return video.fps if np.isfinite(video.fps) and video.fps > 0 else 1 / np.median(np.diff(video.t))


def _smooth_x(video):
    """Position x with a moving average over VIDEO_SMOOTH_S (NaN where x is missing)."""
    window = max(1, int(round(VIDEO_SMOOTH_S * _fps(video))))
    return pd.Series(video.x).rolling(window, center=True, min_periods=window).mean().to_numpy()


def video_velocity(video):
    """Forward velocity [m/s] from the marker position x (NaN where x is missing)."""
    return np.gradient(_smooth_x(video), video.t)


def _value_at(t, values, t_query):
    """Linear interpolation between the two neighbouring samples (NaN if one is NaN)."""
    if not np.isfinite(t_query) or len(t) < 2 or t_query < t[0] or t_query > t[-1]:
        return float("nan")
    i = int(np.clip(np.searchsorted(t, t_query), 1, len(t) - 1))
    w = (t_query - t[i - 1]) / (t[i] - t[i - 1])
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
            return float(t_cross), bool(i - j > 1)
    return float("nan"), False


def find_acceleration_end(t, a, i_peak):
    """First moment after the peak where the forward acceleration falls below 0 [s] (NaN if never)."""
    for i in range(i_peak, len(a) - 1):
        if a[i] >= 0 > a[i + 1]:
            return float(t[i] + a[i] / (a[i] - a[i + 1]) * (t[i + 1] - t[i]))
    return float("nan")


def compression(t, x_smooth):
    """
    The rocking before t₀, from the smoothed position x:
    (number of backward swings incl. the one at t₀, furthest forward position [m],
     mean time between two backward swings [s]).
    A backward swing = a minimum of x that is at least SWING_MIN_DEPTH_M deep.
    """
    nan = float("nan")
    before = (t <= 0.1) & np.isfinite(x_smooth)
    if before.sum() < 10:
        return nan, nan, nan
    t_b, x_b = t[before], x_smooth[before]
    # the minimum at t₀ is at the very end of this part -> add one sample "after" it
    # so that find_peaks sees it as a peak
    minima, _ = find_peaks(np.append(-x_b, -np.inf), prominence=SWING_MIN_DEPTH_M)
    minima = minima[minima < len(x_b)]
    x_forward = float(np.max(x_b[t_b <= 0])) if (t_b <= 0).any() else nan
    period = float(np.mean(np.diff(t_b[minima]))) if len(minima) >= 2 else nan
    return float(len(minima)), x_forward, period


def analyze_start(measurement):
    """SynchronizedMeasurement -> StartAnalysis."""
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
    x_extension = _value_at(t_video, x, 0.0)

    search = (t_video >= 0) & (t_video <= SEARCH_AFTER_S) & np.isfinite(v_video)
    v_max_video = t_v_max_video = nan
    v_max_at_edge = False
    if search.any():
        candidates = np.flatnonzero(search)
        i_max = candidates[np.argmax(v_video[search])]
        v_max_video, t_v_max_video = float(v_video[i_max]), float(t_video[i_max])
        # still accelerating when the marker is lost -> the sled got faster than this
        v_max_at_edge = bool(i_max >= candidates[-1] - EDGE_FRAMES and
                             candidates[-1] < len(t_video) - 1 and
                             t_video[candidates[-1]] < SEARCH_AFTER_S)

    t_zero_pass, zero_pass_in_gap = find_zero_passage(t_video, x)
    v_zero_pass_video = nan if zero_pass_in_gap else _value_at(t_video, v_video, t_zero_pass)

    # ---- IMU: acceleration and velocity --------------------------------------
    t_imu = measurement.imu_t_sync
    a_fwd = imu_forward_acceleration(measurement.imu)

    peak_acc = t_peak_acc = nan
    i_peak = None
    near = (t_imu >= -1.0) & (t_imu <= SEARCH_AFTER_S)
    if near.any():
        i_peak = int(np.flatnonzero(near)[np.argmax(a_fwd[near])])
        peak_acc, t_peak_acc = float(a_fwd[i_peak]), float(t_imu[i_peak])

    v_imu = np.full(len(t_imu), nan)
    from_zero = np.flatnonzero((t_imu >= 0) & (t_imu <= IMU_VELOCITY_S))
    if len(from_zero) > 1:
        i0, i1 = from_zero[0], from_zero[-1] + 1
        v_imu[i0:i1] = cumulative_trapezoid(a_fwd[i0:i1], t_imu[i0:i1], initial=0)
    v_zero_pass_imu = _value_at(t_imu, v_imu, t_zero_pass)

    # ---- acceleration phase: t₀ until a_x < 0 --------------------------------
    t_acc_end = find_acceleration_end(t_imu, a_fwd, i_peak) if i_peak is not None else nan
    if np.isfinite(t_acc_end) and t_acc_end <= 0:
        t_acc_end = nan          # the pull must come after t₀
    v_acc_end_imu = _value_at(t_imu, v_imu, t_acc_end)
    v_acc_end_video = _value_at(t_video, v_video, t_acc_end)

    acc_distance, acc_distance_source = nan, ""
    x_end = _value_at(t_video, x, t_acc_end)
    if np.isfinite(x_end) and np.isfinite(x_extension):
        acc_distance, acc_distance_source = x_end - x_extension, "video"
    elif np.isfinite(t_acc_end):
        inside = np.isfinite(v_imu) & (t_imu <= t_acc_end)
        if inside.sum() > 1:
            acc_distance = float(trapezoid(v_imu[inside], t_imu[inside]))
            acc_distance_source = "IMU"

    # ---- compression (before t₀) ---------------------------------------------
    n_swings, x_forward_swing, swing_period = compression(t_video, x_smooth)

    # ---- steadiness of the sled during the acceleration phase ----------------
    y_range_cm = pitch_rate_max = nan
    if np.isfinite(t_acc_end):
        in_video = (t_video >= 0) & (t_video <= t_acc_end)
        y_part = measurement.video.y[in_video]
        if in_video.any() and np.isfinite(y_part).mean() >= 0.5:      # at least half visible
            y_range_cm = float((np.nanmax(y_part) - np.nanmin(y_part)) * 100)
        in_imu = (t_imu >= 0) & (t_imu <= t_acc_end)
        if in_imu.any():
            pitch_rate_max = float(np.max(np.abs(measurement.imu.gyro[in_imu, 1])))

    return StartAnalysis(
        offset=float(measurement.offset),
        tracking_jumps=[float(t_video[i]) for i in jumps],
        v_max_video=v_max_video, t_v_max_video=t_v_max_video, v_max_at_edge=v_max_at_edge,
        t_zero_pass=t_zero_pass, zero_pass_in_gap=zero_pass_in_gap,
        v_zero_pass_video=v_zero_pass_video, v_zero_pass_imu=v_zero_pass_imu,
        peak_acc=peak_acc, t_peak_acc=t_peak_acc, t_acc_end=t_acc_end,
        v_acc_end_imu=v_acc_end_imu, v_acc_end_video=v_acc_end_video,
        acc_distance=acc_distance, acc_distance_source=acc_distance_source,
        x_extension=x_extension, n_swings=n_swings, x_forward_swing=x_forward_swing,
        swing_period=swing_period, y_range_cm=y_range_cm, pitch_rate_max=pitch_rate_max,
        t_imu=t_imu, a_forward=a_fwd, v_imu=v_imu,
        t_video=t_video, x_video=x, v_video=v_video)


def key_figure_groups(result):
    """
    The key figures in groups: [(group title, [(quantity, value, unit, source), ...]), ...]
    Used for the table in the GUI and the PDF report. value = NaN: no data.
    """
    r = result
    hidden = " (estimated, marker hidden)" if r.zero_pass_in_gap else ""
    groups = []
    if r.tracking_jumps:
        times = ", ".join(f"{t:.2f}" for t in r.tracking_jumps[:5])
        groups.append(("WARNING: data quality", [
            (f"Video position jumps at t = {times} s - marker mixed up? "
             "Video values may be wrong", float(len(r.tracking_jumps)), "", "video"),
        ]))
    return groups + [
        ("Result of the start", [
            # Only the IMU velocities: the video loses the sled when it leaves the picture.
            # The velocity at the end of the acceleration phase IS the max velocity
            # (after that a_x < 0, the sled gets slower).
            ("Velocity at the end of the acceleration phase (= max velocity)",
             r.v_acc_end_imu, "m/s", "IMU"),
            ("Velocity at start position x = 0", r.v_zero_pass_imu, "m/s", "IMU"),
            ("Time from t₀ to x = 0" + hidden, r.t_zero_pass, "s", "video"),
        ]),
        ("Acceleration phase (t₀ until a_x < 0)", [
            ("Duration", r.t_acc_end, "s", "IMU"),
            ("Distance", r.acc_distance, "m", r.acc_distance_source or "–"),
            ("Peak forward acceleration", r.peak_acc, "m/s²", "IMU"),
            ("Time from t₀ to peak acceleration", r.t_peak_acc, "s", "IMU"),
        ]),
        ("Compression (before t₀)", [
            ("Depth of the max extension (behind start)", -r.x_extension, "m", "video"),
            ("Furthest forward swing", r.x_forward_swing, "m", "video"),
            ("Number of backward swings", r.n_swings, "", "video"),
            ("Time between backward swings", r.swing_period, "s", "video"),
        ]),
        ("Sled steadiness in the acceleration phase", [
            ("Vertical movement (range of y)", r.y_range_cm, "cm", "video"),
            ("Max pitch rate |ω_y|", r.pitch_rate_max, "°/s", "IMU"),
        ]),
    ]


def key_figures(result):
    """All key figures as one flat list of (quantity, value, unit, source)."""
    return [row for _, rows in key_figure_groups(result) for row in rows]


def format_value(value, unit):
    """Text for a key figure: '–' for no data, velocities also in km/h."""
    if value is None or not np.isfinite(value):
        return "–"
    if unit == "m/s":
        return f"{value:.2f}  ({value * 3.6:.1f} km/h)"
    if unit == "":
        return f"{value:.0f}"
    if unit in ("cm", "°/s"):
        return f"{value:.1f}"
    return f"{value:.3f}" if unit == "s" else f"{value:.2f}"
