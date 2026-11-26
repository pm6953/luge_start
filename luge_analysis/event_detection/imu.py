# Analysing the filtered IMU-data from imu_processing.py to detect important events:
#   detect_imu_event  -> the MAXIMUM EXTENSION (rearmost position of the sled), used for the synchronization
#   detect_imu_peak   -> the highest forward acceleration (during the pull)

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

from .. import config

# imu.py -> .parent = event_detection -> .parent = luge_analysis -> .parent = luge_start -> data/imu
IMU_FOLDER = Path(__file__).resolve().parent.parent.parent / "data" / "imu"
FILTERED_FILE = IMU_FOLDER / "test_6_filtered.csv"     # file used for the test at the bottom

REST_DURATION_S = 1.0       # the recording starts with the sled at rest for this long


def forward_acceleration(imu):
    """Forward acceleration ax with the offset removed (gravity part from the tilt)."""
    t = np.asarray(imu["t"], dtype=float)
    ax = np.asarray(imu["ax"], dtype=float)

    # Offset = mean of ax in the resting phase at the beginning
    rest = t < REST_DURATION_S
    return ax - ax[rest].mean()


def detect_imu_peak(imu):
    """Return the time [s] (IMU clock) of the biggest forward acceleration (during the pull).

    NOT the maximum extension: that comes earlier, see detect_imu_event."""
    t = np.asarray(imu["t"], dtype=float)
    ax = forward_acceleration(imu)

    i_event = int(np.argmax(ax))     # index of the highest value
    return float(t[i_event])

#last zero befor biggest acceleration = most stretched out body position
def detect_last_zero(imu):
    """Return the time [s] (IMU clock) of the last zero crossing of ax before the biggest forward acceleration."""
    t = np.asarray(imu["t"], dtype=float)
    ax = forward_acceleration(imu)

    i_peak = int(np.argmax(ax))

    # Walk backwards from the peak until ax is no longer positive
    i = i_peak
    while i > 0 and ax[i] > 0:
        i -= 1

    if ax[i] > 0:
        return float(t[0])      # no zero crossing found before the peak

    # Linear interpolation between sample i (<= 0) and i + 1 (> 0) for the exact zero crossing
    t_zero = t[i] + (0 - ax[i]) * (t[i + 1] - t[i]) / (ax[i + 1] - ax[i])
    return float(t_zero)


def forward_velocity(imu):
    """Forward velocity [m/s] = integral of the forward acceleration over time (trapezoidal rule).
    The sled is at rest at the beginning, so v = 0 until the end of the rest phase.
    Integration starts there, so the noise of the resting phase is not summed up (less drift)."""
    t = np.asarray(imu["t"], dtype=float)
    ax = forward_acceleration(imu)

    i_start = int(np.argmax(t >= REST_DURATION_S))      # first sample after the rest phase

    v = np.zeros_like(t)
    dt = np.diff(t[i_start:])
    v[i_start + 1:] = np.cumsum(0.5 * (ax[i_start + 1:] + ax[i_start:-1]) * dt)
    return v

def detect_imu_event(imu):
    """Return the time [s] (IMU clock) of the MAXIMUM EXTENSION = the rearmost position of the sled.

    This is the event for the synchronization with the video: there the video signal x(t) has its
    minimum. At the rearmost position the sled stops moving backward and starts moving forward,
    so the forward VELOCITY (forward_velocity) changes from negative to positive:
      1. the final pull starts when the velocity reaches 90 % of its maximum,
      2. the event is the LAST moment before that where the velocity goes from - to +,
         but only if the sled really moved backward before it and forward after it
         (not just noise around zero),
      3. the exact time is found by linear interpolation between the two samples.
    The biggest forward acceleration (detect_imu_peak) is NOT this moment - it comes later.

    Raises ValueError with a readable message if no event can be found
    (the GUI shows this message in a pop-up window).
    """
    t = np.asarray(imu["t"], dtype=float)
    if len(t) < 10 or np.isnan(np.asarray(imu["ax"], dtype=float)).any():
        raise ValueError("IMU: too few samples or missing values (NaN) in ax.")
    if (t < REST_DURATION_S).sum() < 3 or (t < REST_DURATION_S).all():
        raise ValueError(f"IMU: the recording must start with the sled at rest for {REST_DURATION_S} s.")

    v = forward_velocity(imu)
    i_start = int(np.argmax(t >= REST_DURATION_S))      # first sample after the rest phase

    # The pull must be much faster than the backward swings. If the sled seems to move backward
    # faster than forward, the sensor axis is probably the wrong way round.
    if v.max() <= 0 or -v.min() > v.max():
        raise ValueError("IMU: the sled moves backward faster than it moves forward - does the IMU "
                         "x axis point backwards? (ax must be positive in the direction of travel)")

    i_pull = int(np.argmax(v >= 0.9 * v.max()))         # start of the final pull
    window = max(1, int(round(config.IMU_EVENT_WINDOW_S / np.median(np.diff(t)))))

    best = None
    for c in range(i_start, min(i_pull, len(t) - 1)):
        if not (v[c] < 0 <= v[c + 1]):                  # not a change from backward to forward
            continue
        fastest_back = v[max(i_start, c - window):c + 1].min()
        fastest_fwd = v[c + 1:c + 1 + window].max()
        if fastest_back <= -config.IMU_EVENT_MIN_BACK_SPEED_MS and fastest_fwd >= config.IMU_EVENT_MIN_FWD_SPEED_MS:
            best = c                                    # keep the LAST valid one

    if best is None:
        raise ValueError("IMU: no backward movement followed by the forward pull found. Check that the "
                         "recording starts with the sled at rest, or lower IMU_EVENT_MIN_BACK_SPEED_MS "
                         "in config.py.")

    return float(t[best] + (0.0 - v[best]) * (t[best + 1] - t[best]) / (v[best + 1] - v[best]))


# Runs only when this file is started directly (not when it is imported) - TEST
if __name__ == "__main__":
    

    # Read the filtered file and put it into the format of the project: {"t", "ax", ...}
    table = pd.read_csv(FILTERED_FILE)
    imu = {column: table[column].to_numpy() for column in table.columns}

    t_event = detect_imu_event(imu)
    t_peak = detect_imu_peak(imu)
    ax = forward_acceleration(imu)
    print(f"maximum extension (rearmost position) at t = {t_event:.2f} s")
    print(f"biggest forward acceleration at t = {t_peak:.2f} s")
    print(f"last zero crossing before the biggest peak at t = {detect_last_zero(imu):.2f} s")
    v = forward_velocity(imu)
    print(f"max forward velocity = {v.max():.2f} m/s at t = {imu['t'][np.argmax(v)]:.2f} s")

    # Plot
    plt.plot(imu["t"], ax, label="ax (filtered, offset removed)")
    plt.axvline(t_event, color="red", linestyle="--", label=f"maximum extension: {t_event:.2f} s")
    plt.axvline(t_peak, color="orange", linestyle="--", label=f"biggest acceleration: {t_peak:.2f} s")
    plt.axvline(detect_last_zero(imu), color="green", linestyle="--", label=f"last zero crossing: {detect_last_zero(imu):.2f} s")
    plt.plot(t_peak, ax[np.argmax(ax)], "o", color="orange")            # dot on the peak

    plt.xlabel("time [s]")
    plt.ylabel("ax [m/s²]")
    plt.title("IMU event detection")
    plt.legend()

    # Velocity plot (second window)
    plt.figure()
    plt.plot(imu["t"], v, label="forward velocity")
    plt.axvline(detect_last_zero(imu), color="green", linestyle="--", label="last zero crossing")
    plt.axvline(t_event, color="red", linestyle="--", label="maximum extension")
    plt.xlabel("time [s]")
    plt.ylabel("v [m/s]")
    plt.title("Forward velocity (integrated ax)")
    plt.legend()
    plt.show()
