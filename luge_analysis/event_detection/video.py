# r-prefix = raw string (backslashes are kept literally)
r"""
event_detection/video.py          Owner: Ines
========================

Requirement: "Detect the maximum extension event in the video signal".

What is the maximum extension?
    During the start the athlete rocks the sled back and forth. In the last
    backward swing the arms are fully stretched and the sled is at its
    REARMOST position. From there the athlete pulls the sled forward.

        x(t):   ~~\/~~\/~~~\__/''''''      (forward = up)
                             ^
                      maximum extension

How do we find it in the video signal?
    The rearmost position is a MINIMUM of x(t). But the sled rocks, so there
    are several minima - we need the one right BEFORE the final pull:
      1. smooth x (moving average) and compute the velocity,
      2. the final pull starts when the velocity reaches 90 % of its maximum,
      3. among all minima before that moment, keep the ones that are clearly
         pronounced (not just noise) and take the LAST one,
      4. refine its time to sub-frame accuracy (parabola through 3 points).

The IMU counterpart is in event_detection/imu.py (Julius).
"""

import warnings

import numpy as np

from .. import config


def _moving_average(a, window):
    if window <= 1:
        return a.copy()
    padded = np.pad(a, window // 2, mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")[:len(a)]


def detect_video_event(video):
    """Return the time [s] (video clock) of the maximum extension.

    Raises ValueError with a readable message if no event can be found
    (the GUI shows this message in a pop-up window).
    """
    t, x_raw = video["t"], video["x"]
    valid = ~np.isnan(x_raw)
    if valid.sum() < 10:
        raise ValueError("Video: not enough marker positions to find the maximum extension.")

    fps = 1.0 / np.median(np.diff(t))

    # Fill ALL gaps, only for this analysis (flat at the ends, linear inside)
    x = np.interp(t, t[valid], x_raw[valid])

    # 1. smoothing and velocity
    window = max(1, int(round(config.VIDEO_EVENT_SMOOTH_S * fps)) | 1)   # odd number
    xs = _moving_average(x, window)
    v = np.gradient(xs, t)

    # Only with a manual direction: the automatic one (video_tracking._forward_sign) already
    # makes the last movement forward. (The sled may leave the picture before it is ahead
    # of its start, so "ends behind the start" alone is not an error.)
    last_seen = np.where(valid)[0][-1]
    if config.VIDEO_FORWARD_SIGN is not None and v[last_seen] < 0:
        warnings.warn("The sled moves BACKWARD when it leaves the picture - is VIDEO_FORWARD_SIGN "
                      "in config.py correct? (None = detect the direction automatically)")

    # 2. start of the final pull: first moment with 90 % of the maximum velocity
    #    (only where the marker was really seen: a straight line across a gap is not a pull)
    v_seen = np.where(valid, v, np.nan)
    i_pull = int(np.argmax(v_seen >= 0.9 * np.nanmax(v_seen)))
    if i_pull < 3:
        raise ValueError("Video: the strongest forward movement is at the very start - "
                         "there is no backward swing before it. Check VIDEO_FORWARD_SIGN.")

    # 3. minima before the pull; the last pronounced one is the event
    half = max(1, int(round(config.VIDEO_EVENT_MIN_WINDOW_S * fps)))
    look = max(1, int(round(config.VIDEO_EVENT_LOOKBACK_S * fps)))
    best = None
    for i in range(1, i_pull):
        if xs[i] > xs[max(0, i - half):i + half + 1].min():
            continue                                       # not a local minimum
        before_max = xs[max(0, i - look):i + 1].max()
        after_max = xs[i:min(len(xs), i_pull + half + 1)].max()
        prominence = min(before_max, after_max) - xs[i]    # how deep is the extension?
        if prominence >= config.VIDEO_EVENT_MIN_PROMINENCE_M:
            best = i                                       # keep the LAST valid one

    if best is None:
        raise ValueError("Video: no pronounced backward extension found before the pull. "
                         "Check the marker tracking or lower VIDEO_EVENT_MIN_PROMINENCE_M.")

    # 4. sub-frame refinement (limited to +/- 1 frame)
    i, offset = best, 0.0
    if 0 < i < len(xs) - 1:
        denominator = xs[i - 1] - 2 * xs[i] + xs[i + 1]
        if denominator > 0:
            offset = float(np.clip(0.5 * (xs[i - 1] - xs[i + 1]) / denominator, -1, 1))

    if np.isnan(x_raw[max(0, i - half):i + half + 1]).any():
        warnings.warn("The maximum extension is next to a gap of missing marker data "
                      "- its time is NOT reliable.")

    return float(t[i] + offset / fps)
