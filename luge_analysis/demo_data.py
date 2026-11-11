"""
demo_data.py                      Owner: Pia
============
(Julius and Ines say what the test data must look like: IMU format / video format)

Creates SYNTHETIC test data, because we do not have a real recording yet:
    demo_data/demo_video.mp4 : side view of a sled with ArUco marker 42
    demo_data/demo_imu.csv   : IMU data of the same movement

The simulated start:
    0 - 1.5 s     sled at rest
    1.5 - 4.94 s  rocking back and forth, the swings get bigger
    4.94 s        maximum extension (rearmost position)
    after that    explosive pull forward

The IMU was "started 2.35 s before the camera". So if the synchronization
works, the GUI must show an offset of about 2.35 s.
"""

import os

import cv2
import numpy as np
import pandas as pd

from . import config

TRUE_OFFSET = 2.35     # [s] the IMU clock is 2.35 s ahead of the video clock
FPS = 60               # video frame rate
IMU_RATE = 200         # IMU samples per second
PX_PER_M = 250         # scale of the synthetic camera [pixel per metre]
DURATION = 6.5         # length of the video [s]
T_EXTENSION = 4.9375   # time of the maximum extension (video clock) [s]


def sled_position(t):
    """Forward position x [m] of the sled at the times t (video clock)."""
    x = np.zeros_like(t)

    # Rocking: sine wave whose amplitude grows from 0 (at 1.5 s) to 0.3 m
    # (at 4.0 s) and then stays constant. Because the amplitude is constant in
    # the last swing, the velocity is exactly 0 at the maximum extension, so
    # the pull can start smoothly from there.
    rocking = (t >= 1.5) & (t < T_EXTENSION)
    amplitude = 0.3 * np.minimum(1.0, (t[rocking] - 1.5) / 2.5)
    x[rocking] = amplitude * np.sin(2 * np.pi * 0.8 * (t[rocking] - 1.5))

    # Pull: starts at the rearmost position (-0.3 m), constant acceleration
    # of 10 m/s^2 for 0.4 s, then constant speed
    tau = t[t >= T_EXTENSION] - T_EXTENSION
    x_pull = np.where(tau < 0.4,
                      0.5 * 10 * tau ** 2,
                      0.5 * 10 * 0.4 ** 2 + 10 * 0.4 * (tau - 0.4))
    x[t >= T_EXTENSION] = -0.3 + x_pull
    return x


def generate_demo_data(folder):
    os.makedirs(folder, exist_ok=True)

    # ---- video --------------------------------------------------------------
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICTIONARY)
    marker_px = int(config.MARKER_LENGTH_M * PX_PER_M)
    marker = cv2.aruco.generateImageMarker(aruco_dict, config.MARKER_ID, marker_px)
    # The detector needs a white border around the marker
    marker = cv2.copyMakeBorder(marker, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    size = marker.shape[0]

    video_path = os.path.join(folder, "demo_video.mp4")
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (960, 540))
    t_video = np.arange(0, DURATION, 1 / FPS)
    for x in sled_position(t_video):
        frame = np.full((540, 960, 3), 180, np.uint8)           # grey background
        left = int(200 + x * PX_PER_M)                          # marker position in pixels
        if 0 <= left and left + size <= 960:                    # only draw if inside the image
            frame[250:250 + size, left:left + size] = marker
        writer.write(frame)
    writer.release()

    # ---- IMU ----------------------------------------------------------------
    t_imu = np.arange(0, DURATION + TRUE_OFFSET, 1 / IMU_RATE)   # IMU clock
    t_true = t_imu - TRUE_OFFSET                                  # same moments on the video clock
    # acceleration = 2nd derivative of the position
    a_forward = np.gradient(np.gradient(sled_position(t_true), t_true), t_true)
    noise = np.random.default_rng(0).normal(0, 0.05, (6, len(t_imu)))

    imu = pd.DataFrame({
        "time": t_imu,
        "ax": a_forward + noise[0],          # x axis points forward
        "ay": noise[1],
        "az": 9.81 + noise[2],               # z axis points up -> gravity
        "gx": noise[3],
        "gy": 0.03 * a_forward + noise[4],   # sled pitches a little
        "gz": noise[5],
    })
    imu_path = os.path.join(folder, "demo_imu.csv")
    imu.to_csv(imu_path, index=False)

    return {"video": video_path, "imu": imu_path}
