# Filtering the IMU-data (important channels: ax, ay, az, ωx, ωy, ωz) and remove noise and outliers. The filtered data is then used for event detection in imu.py

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
import matplotlib.pyplot as plt             # plotting both csvs for visual comparison
from pathlib import Path
#from . import config


# --- Settings ---
# Folder with the IMU recordings, built from the location of this file (imu_processing.py),
# so it works no matter where Python is started from:
# this file -> .parent = luge_analysis -> .parent = luge_start -> data/imu
IMU_FOLDER = Path(__file__).resolve().parent.parent / "data" / "imu"
TEST_FILE = IMU_FOLDER / "test_5.csv"     # file used for the test at the bottom


def read_xsens_csv(csv_path):
    """Read an Xsens DOT csv: skips the info lines above the header and the first all-zero sample."""
    # Find the header line (the first line that starts with "PacketCounter"),
    # so it works no matter how many info lines the file has
    with open(csv_path, encoding="utf-8") as file:
        for line_number, line in enumerate(file):
            if line.startswith("PacketCounter"):
                header_row = line_number
                break

    table = pd.read_csv(csv_path, skiprows=header_row)

    # The first sample is all zeros (start-up artifact of the sensor) -> remove it
    return table.iloc[1:].reset_index(drop=True)


def filter_imu_csv(csv_path, cutoff_hz=5, order=4, save=True):
    """Read an Xsens DOT csv, filter the six channels and (optionally) save <name>_filtered.csv."""
    csv_path = Path(csv_path)

    table = read_xsens_csv(csv_path)

    # Cut out the Euler angles; "table" still has all columns, the CSV file is not changed
    table_imu = table.drop(columns=["Euler_X", "Euler_Y", "Euler_Z"])

    # Time axis in seconds, starting at 0 (SampleTimeFine is in microseconds)
    table_imu["t"] = (table_imu["SampleTimeFine"] - table_imu["SampleTimeFine"].iloc[0]) * 1e-6

    # Sample rate in Hz, calculated from the time axis
    fs = 1 / table_imu["t"].diff().median()
    nyquist = fs / 2                             # cutoff_hz must be below this (30 Hz at 60 Hz sample rate)

    # Butterworth filter design
    b, a = butter(order, cutoff_hz / nyquist, btype="low")

    # Filter only the important channels (ax, ay, az, ωx, ωy, ωz)
    channels = ["Acc_X", "Acc_Y", "Acc_Z", "Gyr_X", "Gyr_Y", "Gyr_Z"]
    table_filtered = table_imu.copy()           # .copy so I'm able to compare afterwards
    table_filtered[channels] = filtfilt(b, a, table_imu[channels], axis=0)

    # Keep only the time axis and the six filtered channels, with short names
    table_export = table_filtered[["t"] + channels].rename(columns={
        "Acc_X": "ax", "Acc_Y": "ay", "Acc_Z": "az",
        "Gyr_X": "gx", "Gyr_Y": "gy", "Gyr_Z": "gz"})

    if save:
        # same folder, same name + "_filtered" (index=False: don't write the row numbers)
        table_export.to_csv(csv_path.with_name(csv_path.stem + "_filtered.csv"), index=False)

    return table_export


# Runs only when this file is started directly (not when it is imported) - TEST
if __name__ == "__main__":
    # TEST_FILE is handed to the function and lands in its parameter csv_path
    filtered = filter_imu_csv(TEST_FILE)

    # Plotting the original and filtered data for visual comparison
    raw = read_xsens_csv(TEST_FILE)
    t_raw = (raw["SampleTimeFine"] - raw["SampleTimeFine"].iloc[0]) * 1e-6

    plt.plot(t_raw, raw["Acc_X"], label="raw", alpha=0.5)
    plt.plot(filtered["t"], filtered["ax"], label="filtered")
    plt.xlabel("time [s]")
    plt.ylabel("ax [m/s²]")
    plt.legend()
    plt.show()
