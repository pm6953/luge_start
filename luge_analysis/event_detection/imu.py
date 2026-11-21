# Analysing the filtered IMU-data from imu_processing.py to detect important events, especially the luge start (highest acceleration in x-direction)

import numpy as np
import pandas as pd
from pathlib import Path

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


# Runs only when this file is started directly (not when it is imported) - TEST
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Read the filtered file and put it into the format of the project: {"t", "ax", ...}
    table = pd.read_csv(FILTERED_FILE)
    imu = {column: table[column].to_numpy() for column in table.columns}

    t_event = detect_imu_event(imu)
    ax = forward_acceleration(imu)
    print(f"forward movement starts at t = {t_event:.2f} s")

    # Plot
    plt.plot(imu["t"], ax, label="ax (filtered, offset removed)")
    plt.axvline(t_event, color="red", linestyle="--", label=f"forward movement starts: {t_event:.2f} s")
    plt.plot(t_event, ax[np.argmax(ax)], "ro")            # red dot on the peak

    plt.xlabel("time [s]")
    plt.ylabel("ax [m/s²]")
    plt.title("IMU event detection")
    plt.legend()
    plt.show()
