"""
synchronization.py                Owner: Ines
==================

Requirement: "Bring both measurements onto one common time axis".

The IMU and the camera were started at different moments, so their clocks
differ by an unknown offset. Both measurements contain the same physical
moment: the MAXIMUM EXTENSION of the sled = its REARMOST position, where it stops
moving backward and starts moving forward (velocity = 0). We find it in each signal

    t_video_event  (video clock)   minimum of x(t)                     event_detection/video.py          (Ines)
    t_imu_event    (IMU clock)     forward velocity changes - -> +     event_detection/imu.py            (Julius)

IMPORTANT: it must be the SAME moment on both sides. The biggest forward
acceleration (detect_imu_peak in imu.py) is NOT this moment - it comes later, during
the pull - and must not be used for the synchronization.

The IMU event comes from an integrated velocity (drift!) and is only right to about
+/- 0.3 s, so the offset is then refined: the video velocity and the IMU velocity are
compared in the seconds before the event, and the shift where they match best is used
(refine_offset). t_imu_event is then t_video_event + this offset.

Finally both time axes are shifted so that this moment becomes t = 0:

    t_sync = t - t_event

    offset = t_imu_event - t_video_event
           = how much the IMU clock is AHEAD of the video clock [s]

No resampling is needed for plotting: each signal keeps its own samples
(video 60 fps, IMU e.g. 60 Hz) and only gets a new time axis "t_sync".
If you need both on the SAME samples, use resample_imu_to_video().

Interface (see README):
    synchronize(video, imu) -> (t_video_event, t_imu_event, offset)
    adds the key "t_sync" to BOTH dictionaries.

    crop_to_common_range(video, imu) -> (video_view, imu_view, t_start, t_end)
    OPTIONAL, for the display: only the time range where BOTH measurements have data.
"""

import warnings

import numpy as np

from . import config
from .event_detection import detect_imu_event, detect_video_event
from .event_detection.imu import forward_velocity

# The video and the IMU recording must overlap at least this long [s] after the
# synchronization, otherwise the offset is certainly wrong.
MIN_OVERLAP_S = 1.0

# Fine adjustment (refine_offset): compare the velocities in the last REFINE_WINDOW_S seconds
# before the video event, search +/- REFINE_SEARCH_S around the offset from the events, and only
# accept the result if the velocities match with at least this correlation.
REFINE_WINDOW_S = 6.0
REFINE_SEARCH_S = 0.5
REFINE_MIN_CORRELATION = 0.8

# Sync check (check_synchronization): warning if the velocities match worse than this, or best
# when shifted by more than CHECK_MAX_LAG_S. Measured on test_7 - test_9: correct offset
# r = 0.92 - 0.97; offset wrong by ONE rocking swing (the event on the wrong swing, ~5 s)
# r = 0.50 - 0.69 - the rocking repeats itself, so a wrong swing still matches a bit.
CHECK_MIN_CORRELATION = 0.75
CHECK_MAX_LAG_S = 0.1


def _check_signal(signal, name, keys):
    """Raise a readable error if the dictionary is not usable (the GUI shows it in a pop-up)."""
    for key in keys:
        if key not in signal:
            raise ValueError(f"{name}: the data has no '{key}' entry.")
    t = np.asarray(signal["t"], dtype=float)
    if len(t) < 10:
        raise ValueError(f"{name}: too few samples ({len(t)}).")
    if np.isnan(t).any() or np.any(np.diff(t) <= 0):
        raise ValueError(f"{name}: the time axis must be increasing and without gaps (NaN).")
    for key in keys:
        if len(np.asarray(signal[key])) != len(t):
            raise ValueError(f"{name}: '{key}' and 't' have different lengths.")


def synchronize(video, imu):
    """Put video and IMU on one time axis (event at t = 0).

    Returns (t_video_event, t_imu_event, offset) and adds "t_sync" to both dictionaries.
    Raises ValueError if the data is unusable or an event is not found.
    """
    _check_signal(video, "Video", ["t", "x"])
    _check_signal(imu, "IMU", ["t", "ax"])

    # Both functions find the REARMOST position of the sled (maximum extension) and raise a
    # ValueError with a readable text if they find nothing
    t_video_event = detect_video_event(video)
    t_imu_event = detect_imu_event(imu)

    # Fine adjustment: the IMU event comes from an integrated (drifting) velocity and can be
    # off by a few tenths of a second, so the offset is refined by matching the velocities
    offset, video["sync_refinement"] = refine_offset(video, imu, t_video_event, t_imu_event - t_video_event)
    t_imu_event = t_video_event + offset

    video["t_sync"] = np.asarray(video["t"], dtype=float) - t_video_event
    imu["t_sync"] = np.asarray(imu["t"], dtype=float) - t_imu_event

    # Check 1: both recordings must overlap on the common axis
    start = max(video["t_sync"][0], imu["t_sync"][0])
    end = min(video["t_sync"][-1], imu["t_sync"][-1])
    if end - start < MIN_OVERLAP_S:
        raise ValueError(f"After synchronization video and IMU overlap only {max(0.0, end - start):.2f} s "
                         "- the events were probably not found at the same moment.")

    # Check 2: do the signals really look alike? (see check_synchronization)
    video["sync_info"] = check_synchronization(video, imu)
    video["sync_range"] = common_time_range(video, imu)
    return t_video_event, t_imu_event, offset


def refine_offset(video, imu, t_video_event, offset):
    """Fine adjustment of the offset (IMU clock - video clock) [s].

    The event times give a first offset that is right to about +/- 0.3 s. Here the forward
    velocity from the video (derivative of x) is compared with the IMU velocity (forward_velocity)
    in the last REFINE_WINDOW_S seconds before the video event (the rocking), for every shift
    within +/- REFINE_SEARCH_S of the first offset. The shift where they match best is used.
    (Over the whole recording this would be ambiguous - the rocking repeats itself - so only
    a small search range around the first offset is allowed.)

    Returns (offset, info) with info = {"shift": change of the offset [s], "correlation": r}.
    If the velocities do not match well (r < REFINE_MIN_CORRELATION) the first offset is kept.
    """
    t = np.asarray(video["t"], dtype=float)
    x_raw = np.asarray(video["x"], dtype=float)
    valid = ~np.isnan(x_raw)
    info = {"shift": 0.0, "correlation": np.nan}
    if valid.sum() < 10:
        return offset, info

    fps = 1.0 / np.median(np.diff(t))
    x = np.interp(t, t[valid], x_raw[valid])
    v_video = np.gradient(_moving_average(x, max(1, int(round(0.1 * fps)) | 1)), t)

    use = valid & (t >= t_video_event - REFINE_WINDOW_S) & (t <= t_video_event + 0.3)
    if use.sum() < 2 * fps or v_video[use].std() == 0:
        return offset, info

    t_imu = np.asarray(imu["t"], dtype=float)
    v_imu = forward_velocity(imu)
    best = (-np.inf, offset)
    step = min(1.0 / fps, np.median(np.diff(t_imu)))
    for candidate in np.arange(offset - REFINE_SEARCH_S, offset + REFINE_SEARCH_S + step / 2, step):
        v = np.interp(t[use] + candidate, t_imu, v_imu, left=np.nan, right=np.nan)
        if np.isnan(v).any() or v.std() == 0:
            continue
        r = float(np.corrcoef(v, v_video[use])[0, 1])
        if r > best[0]:
            best = (r, float(candidate))

    if not np.isfinite(best[0]) or best[0] < REFINE_MIN_CORRELATION:
        warnings.warn("Fine adjustment of the synchronization not possible: video and IMU velocity "
                      f"do not match well (correlation {best[0]:.2f}). The event times are used as they are.")
        info["correlation"] = best[0] if np.isfinite(best[0]) else np.nan
        return offset, info
    return best[1], {"shift": best[1] - offset, "correlation": best[0]}


def _moving_average(a, window):
    if window <= 1:
        return a.copy()
    padded = np.pad(a, window // 2, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")[:len(a)]


def check_synchronization(video, imu, max_lag_s=0.5):
    """Check the synchronization: compare the forward VELOCITY from the video with the IMU velocity.

      video velocity : derivative of x (smoothed over 0.1 s)
      IMU velocity   : forward_velocity (forward axis and sign from config.py, drift removed)
    Both are compared over the whole MOVEMENT (movement_time_range: all rocking swings and the
    start of the pull), on the synchronized time axis, for shifts of up to +/- max_lag_s.
    (Velocities instead of accelerations: the acceleration from the video is a 2nd derivative of
    the position and much too noisy for this comparison.)
    If the synchronization is perfect, the best match is at lag = 0.
      "lag"         : shift [s] with the best match (should be close to 0);
                      the video at t_sync matches the IMU at t_sync - lag
      "correlation" : how well they match at that shift (1 = perfect)
    A warning is issued if the match is poor. Returns a dictionary.
    """
    t = np.asarray(video["t"], dtype=float)
    t_sync = np.asarray(video["t_sync"], dtype=float)
    x_raw = np.asarray(video["x"], dtype=float)
    valid = ~np.isnan(x_raw)
    if valid.sum() < 10:
        return {"lag": np.nan, "correlation": np.nan}

    fps = 1.0 / np.median(np.diff(t))
    x = np.interp(t, t[valid], x_raw[valid])
    v_video = np.gradient(_moving_average(x, max(1, int(round(0.1 * fps)) | 1)), t)

    start, end = movement_time_range(t_sync, x_raw, imu["t_sync"])
    use = valid & (t_sync >= start) & (t_sync <= end)
    if use.sum() < 10 or v_video[use].std() == 0:
        return {"lag": np.nan, "correlation": np.nan}

    imu_t_sync = np.asarray(imu["t_sync"], dtype=float)
    v_imu = forward_velocity(imu)

    def correlation(lag):
        v = np.interp(t_sync[use] - lag, imu_t_sync, v_imu, left=np.nan, right=np.nan)
        ok = ~np.isnan(v)
        if ok.sum() < 10 or v[ok].std() == 0:
            return np.nan
        return float(np.corrcoef(v_video[use][ok], v[ok])[0, 1])

    max_shift = int(round(max_lag_s * fps))
    lags = np.arange(-max_shift, max_shift + 1) / fps
    values = np.array([correlation(lag) for lag in lags])
    if np.isnan(values).all():
        return {"lag": np.nan, "correlation": np.nan}
    best = int(np.nanargmax(values))
    result = {"lag": float(lags[best]), "correlation": float(values[best])}

    if result["correlation"] < CHECK_MIN_CORRELATION:
        warnings.warn("Video and IMU velocity do not match well "
                      f"(correlation {result['correlation']:.2f}) - check the synchronization.")
    elif abs(result["lag"]) > CHECK_MAX_LAG_S:
        warnings.warn(f"Video and IMU match best when shifted by {result['lag']:.2f} s - "
                      "the event times may be inaccurate.")
    return result


def resample_imu_to_video(video, imu):
    """OPTIONAL: IMU signals on the video samples (uses the common axis t_sync).

    Returns a new dictionary with "t_sync" = video["t_sync"] and the IMU channels
    linearly interpolated. Outside the IMU recording the values are NaN.
    """
    out = {"t_sync": np.asarray(video["t_sync"], dtype=float)}
    for key in ("ax", "ay", "az", "gx", "gy", "gz"):
        if key in imu:
            out[key] = np.interp(out["t_sync"], imu["t_sync"], np.asarray(imu[key], dtype=float),
                                 left=np.nan, right=np.nan)
    return out


# -----------------------------------------------------------------------------
# Only show the part where BOTH measurements have data
# -----------------------------------------------------------------------------
def common_time_range(video, imu):
    """(t_start, t_end) on the synchronized axis where video AND IMU have data.

    - Video: from the first to the last frame with a known sled position (before
      the marker is first seen / after the sled has left the picture there is nothing).
    - IMU: its whole recording.
    Needs "t_sync" in both dictionaries (call synchronize() first).
    """
    valid = ~np.isnan(np.asarray(video["x"], dtype=float))
    if not valid.any():
        raise ValueError("Video: no marker position available - nothing to show.")
    t_video = np.asarray(video["t_sync"], dtype=float)[valid]
    t_imu = np.asarray(imu["t_sync"], dtype=float)

    start = max(t_video[0], t_imu[0])
    end = min(t_video[-1], t_imu[-1])
    if end <= start:
        raise ValueError("Video and IMU have no common time range after the synchronization.")
    return float(start), float(end)


def movement_time_range(video_t_sync, x, imu_t_sync):
    """(t_start, t_end) on the synchronized axis with only the INTERESTING part of the recording.

    Before the start the sled often stands still for a long time, and after it has left the
    picture the video has no position any more. Shown is only:
        from  config.PLOT_MARGIN_BEFORE_S  before the sled starts to move
              (|x| > config.VIDEO_MOVEMENT_THRESHOLD_M for the first time)
        to    config.PLOT_MARGIN_AFTER_S   after the last frame with a sled position,
    and always only where BOTH devices recorded.
    """
    video_t_sync = np.asarray(video_t_sync, dtype=float)
    imu_t_sync = np.asarray(imu_t_sync, dtype=float)
    x = np.asarray(x, dtype=float)
    both_start = max(video_t_sync[0], imu_t_sync[0])
    both_end = min(video_t_sync[-1], imu_t_sync[-1])

    valid = ~np.isnan(x)
    if not valid.any():
        return float(both_start), float(both_end)
    moving = valid & (np.abs(x) > config.VIDEO_MOVEMENT_THRESHOLD_M)
    t_move = video_t_sync[moving][0] if moving.any() else video_t_sync[valid][0]
    t_last = video_t_sync[valid][-1]

    start = max(both_start, t_move - config.PLOT_MARGIN_BEFORE_S)
    end = min(both_end, t_last + config.PLOT_MARGIN_AFTER_S)
    if end <= start:
        return float(both_start), float(both_end)
    return float(start), float(end)


def crop_to_common_range(video, imu):
    """Copies of video and IMU that contain only the samples inside the common time range.

    The ORIGINAL dictionaries stay unchanged (so loading another file later still works).
    Every array with one entry per sample is cut; all other entries are copied as they are.
    Returns (video_view, imu_view, t_start, t_end).
    """
    t_start, t_end = common_time_range(video, imu)

    def cut(signal):
        t_sync = np.asarray(signal["t_sync"], dtype=float)
        keep = (t_sync >= t_start) & (t_sync <= t_end)
        out = {}
        for key, value in signal.items():
            if isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == len(keep):
                out[key] = value[keep]
            else:
                out[key] = value
        return out

    return cut(video), cut(imu), t_start, t_end
