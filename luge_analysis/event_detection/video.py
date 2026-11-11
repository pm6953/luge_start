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
    The rearmost position is simply the MINIMUM of x(t).

The IMU counterpart is in event_detection/imu.py (Julius).
"""

import numpy as np
import pandas as pd


def detect_video_event(video):
    """Return the time [s] (video clock) of the maximum extension."""
    # A light moving average (5 frames) removes pixel noise, so that the
    # minimum is not decided by a single noisy frame. pandas ignores the NaN
    # values (frames without marker) automatically.
    x_smooth = pd.Series(video["x"]).rolling(5, center=True, min_periods=1).mean()

    i_event = int(np.nanargmin(x_smooth))   # index of the rearmost position
    return video["t"][i_event]
