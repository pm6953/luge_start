"""
imu_processing.py                 Owner: Julius
=================

Requirement: "Use IMU to measure starting movement a_x-z, w_x-z".

Loads the IMU recording from a CSV file. The column names are set in
config.IMU_COLUMNS.

Result: a dictionary with
    "t"              : time [s], starting at 0
    "ax", "ay", "az" : accelerations [m/s^2]
    "gx", "gy", "gz" : angular velocities [rad/s]
"""

import numpy as np
import pandas as pd

from . import config


def load_imu_csv(csv_path):
    """Read the CSV file and return the IMU signals as numpy arrays."""
    table = pd.read_csv(csv_path)

    # Check that all columns from the config exist in the file
    for column in config.IMU_COLUMNS.values():
        if column not in table.columns:
            raise ValueError(
                f"Column '{column}' not found in the CSV file.\n"
                f"Columns in the file: {list(table.columns)}\n"
                "Please adapt IMU_COLUMNS in config.py.")

    imu = {}
    for key, column in config.IMU_COLUMNS.items():
        imu[key] = table[column].to_numpy(dtype=float)

    # Time in seconds, starting at 0
    imu["t"] = imu.pop("time") * config.IMU_TIME_TO_SECONDS
    imu["t"] = imu["t"] - imu["t"][0]
    return imu


def forward_acceleration(imu):
    """
    Acceleration in the direction of travel with the sensor offset removed.

    Even when the sled does not move, the IMU measures a small value
    (sensor offset, part of gravity if the sensor is tilted). We measure this
    value during the rest period at the beginning and subtract it.
    """
    a = config.IMU_FORWARD_SIGN * imu[config.IMU_FORWARD_AXIS]
    at_rest = imu["t"] < config.IMU_REST_DURATION_S
    return a - np.mean(a[at_rest])
