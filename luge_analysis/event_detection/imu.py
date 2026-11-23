# Analysing the filtered IMU-data from imu_processing.py to detect important events, especially the luge start (highest acceleration in x-direction)

import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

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


def detect_imu_event(imu):
    """Return the time [s] (IMU clock) where the forward movement starts = the biggest forward acceleration."""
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


# Runs only when this file is started directly (not when it is imported) - TEST
if __name__ == "__main__":
    

    # Read the filtered file and put it into the format of the project: {"t", "ax", ...}
    table = pd.read_csv(FILTERED_FILE)
    imu = {column: table[column].to_numpy() for column in table.columns}

    t_event = detect_imu_event(imu)
    ax = forward_acceleration(imu)
    print(f"forward movement starts at t = {t_event:.2f} s")
    print(f"last zero crossing before the biggest peak at t = {detect_last_zero(imu):.2f} s")
    v = forward_velocity(imu)
    print(f"max forward velocity = {v.max():.2f} m/s at t = {imu['t'][np.argmax(v)]:.2f} s")

    # Plot
    plt.plot(imu["t"], ax, label="ax (filtered, offset removed)")
    plt.axvline(t_event, color="red", linestyle="--", label=f"forward movement starts: {t_event:.2f} s")
    plt.axvline(detect_last_zero(imu), color="green", linestyle="--", label=f"last zero crossing: {detect_last_zero(imu):.2f} s")
    plt.plot(t_event, ax[np.argmax(ax)], "ro")            # red dot on the peak

    plt.xlabel("time [s]")
    plt.ylabel("ax [m/s²]")
    plt.title("IMU event detection")
    plt.legend()

    # Velocity plot (second window)
    plt.figure()
    plt.plot(imu["t"], v, label="forward velocity")
    plt.axvline(detect_last_zero(imu), color="green", linestyle="--", label="last zero crossing")
    plt.axvline(t_event, color="red", linestyle="--", label="biggest acceleration")
    plt.xlabel("time [s]")
    plt.ylabel("v [m/s]")
    plt.title("Forward velocity (integrated ax)")
    plt.legend()
    plt.show()
