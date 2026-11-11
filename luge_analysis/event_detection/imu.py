# r-prefix = raw string (backslashes are kept literally)
r"""
event_detection/imu.py            Owner: Julius
======================

Requirement: "Analyze IMU data and detect the corresponding event".

What is the maximum extension?
    During the start the athlete rocks the sled back and forth. In the last
    backward swing the arms are fully stretched and the sled is at its
    REARMOST position. From there the athlete pulls the sled forward.

How do we find it in the IMU signal?
    The IMU does not measure position, only acceleration.
    At the rearmost position the sled stops moving backwards and starts
    moving forwards, i.e. the VELOCITY changes from negative to positive.
    -> integrate the acceleration to get the velocity
    -> the event is the last zero crossing (- to +) of the velocity
       before the big acceleration peak of the pull.

The video counterpart is in event_detection/video.py (Ines).
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid

from ..imu_processing import forward_acceleration


def detect_imu_event(imu):
    """Return the time [s] (IMU clock) of the maximum extension."""
    t = imu["t"]
    a = forward_acceleration(imu)

    # Velocity = integral of the acceleration (starts at 0, sled at rest)
    v = cumulative_trapezoid(a, t, initial=0)

    # The pull is the strongest forward acceleration of the whole recording
    i_peak = int(np.argmax(a))

    # All indices where v changes from negative to positive ...
    crossings = np.where((v[:-1] < 0) & (v[1:] >= 0))[0]
    # ... but only those before the pull
    crossings = crossings[crossings < i_peak]

    if len(crossings) == 0:
        # Should not happen; as a fallback use the acceleration peak
        return t[i_peak]

    i = crossings[-1]   # the last crossing before the pull
    # Linear interpolation between sample i and i+1 for a more exact time
    fraction = -v[i] / (v[i + 1] - v[i])
    return t[i] + fraction * (t[i + 1] - t[i])
