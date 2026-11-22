"""
synchronization.py                Owner: Ines
==================

Requirement: "Bring both measurements onto one common time axis".

The IMU and the camera were started at different moments, so their clocks
differ by an unknown offset. Both measurements contain the same physical
moment: the MAXIMUM EXTENSION of the sled. We find it in each signal

    t_video_event  (video clock)   from event_detection/video.py   (Ines)
    t_imu_event    (IMU clock)     from event_detection/imu.py     (Julius)

and shift both time axes so that this moment becomes t = 0:

    t_sync = t - t_event

    offset = t_imu_event - t_video_event
           = how much the IMU clock is AHEAD of the video clock [s]

No resampling is needed for plotting: each signal keeps its own samples
(video 60 fps, IMU e.g. 60 Hz) and only gets a new time axis "t_sync".
If you need both on the SAME samples, use resample_imu_to_video().

Interface (see README):
    synchronize(video, imu) -> (t_video_event, t_imu_event, offset)
    adds the key "t_sync" to BOTH dictionaries.
"""

import warnings

import numpy as np

from .event_detection import detect_imu_event, detect_video_event

# The video and the IMU recording must overlap at least this long [s] after the
# synchronization, otherwise the offset is certainly wrong.
MIN_OVERLAP_S = 1.0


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

    # Both functions raise a ValueError with a readable text if they find nothing
    t_video_event = detect_video_event(video)
    t_imu_event = detect_imu_event(imu)
    offset = t_imu_event - t_video_event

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
    return t_video_event, t_imu_event, offset


def _moving_average(a, window):
    if window <= 1:
        return a.copy()
    padded = np.pad(a, window // 2, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")[:len(a)]


def check_synchronization(video, imu, max_lag_s=0.5):
    """Compare the acceleration from the video with the IMU acceleration a_x.

    If the synchronization is perfect, the video acceleration (2nd derivative
    of x) and a_x have the same shape, so the best match is at lag = 0.
      "lag"         : shift [s] with the best match (should be close to 0)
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
    window = max(1, int(round(0.15 * fps)) | 1)
    a_video = np.gradient(np.gradient(_moving_average(x, window), t), t)

    # IMU a_x on the sample times of the video (common axis t_sync).
    # NaN where the IMU recording does not cover the video.
    a_imu_raw = np.interp(t_sync, imu["t_sync"], np.asarray(imu["ax"], dtype=float),
                          left=np.nan, right=np.nan)
    ok = ~np.isnan(a_imu_raw)
    a_imu = _moving_average(np.nan_to_num(a_imu_raw), window)

    def correlation(shift):
        # shift the IMU signal by `shift` samples and compare on the valid part
        a2 = np.roll(a_imu, shift)
        ok2 = np.roll(ok, shift)
        use = ok & ok2
        if use.sum() < 10 or a_video[use].std() == 0 or a2[use].std() == 0:
            return np.nan
        return float(np.corrcoef(a_video[use], a2[use])[0, 1])

    max_shift = int(round(max_lag_s * fps))
    shifts = np.arange(-max_shift, max_shift + 1)
    values = np.array([correlation(s) for s in shifts])
    if np.isnan(values).all():
        return {"lag": np.nan, "correlation": np.nan}
    best = int(np.nanargmax(values))
    result = {"lag": float(shifts[best] / fps), "correlation": float(values[best])}

    if result["correlation"] < 0.5:
        warnings.warn("Video and IMU acceleration do not match well "
                      f"(correlation {result['correlation']:.2f}) - check the synchronization.")
    elif abs(result["lag"]) > 0.1:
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
