# Filtering the IMU-data (important channels: ax, ay, az, ωx, ωy, ωz) and remove noise and outliers. The filtered data is then used for event detection in imu.py

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

from . import config

# Import the csv file
# Path to the CSV file, built from the location of this file (imu_processing.py),
# so it works no matter where Python is started from:
# this file -> .parent = luge_analysis -> .parent = luge_start -> data/imu/<file>
from pathlib import Path

csv_path = Path(__file__).resolve().parent.parent / "data" / "imu" / "xsens_dot_example_luge_start.csv"

table = pd.read_csv(csv_path, skiprows=10) #skips the first 10 lines 
print(table.head())


# Cut out the Euler angles; "table" still has all columns, the CSV file is not changed
table_imu = table.drop(columns=["Euler_X", "Euler_Y", "Euler_Z"])


# Sample rate in Hz (SampleTimeFine is in microseconds)
fs = 60
nyquist = fs / 2      # = 30 Hz

# Filter settings
cutoff_hz = 10        # must be below the Nyquist frequency (30 Hz)
order = 4             # filter order

# Butterworth filter design
b, a = butter(order, cutoff_hz / nyquist, btype='low')

# Filter only the important channels (ax, ay, az, ωx, ωy, ωz)
channels = ["Acc_X", "Acc_Y", "Acc_Z", "Gyr_X", "Gyr_Y", "Gyr_Z"]
table_filtered = table_imu.copy()                                           # .copy so I'm able to compare afterwards
table_filtered[channels] = filtfilt(b, a, table_imu[channels], axis=0)