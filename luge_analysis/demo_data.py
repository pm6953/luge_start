"""
demo_data.py                      Owner: Pia
============
(Julius and Ines say what the test data must look like: IMU format / video format)

SYNTHETIC test data, because we do not have a real recording yet.

Two ways to use it:
    make_demo_measurement()    -> SynchronizedMeasurement directly in memory
    generate_demo_data(folder) -> writes demo_video.mp4 and demo_imu.csv
                                  (to test the real file loaders, used by
                                  notebooks/experiments/test_video_markers.py)
Both use the same simulated movement.

The simulated start:
    0 - 1.5 s     sled at rest
    1.5 - 4.94 s  rocking back and forth, the swings get bigger
    4.94 s        maximum extension (rearmost position)
    after that    explosive pull forward

The IMU was "started 2.35 s before the camera", so the offset between the
two clocks is 2.35 s.
"""

import os

import cv2
import numpy as np
import pandas as pd

from . import config
from .models import ImuData, SynchronizedMeasurement, VideoTrack

TRUE_OFFSET = 2.35     # [s] the IMU clock is 2.35 s ahead of the video clock
FPS = 60               # video frame rate [frames/s]
IMU_RATE = 200         # IMU samples per second [Hz]
PX_PER_M = 250         # scale of the synthetic camera [pixel per metre]
DURATION = 6.5         # length of the video [s]
T_EXTENSION = 4.9375   # time of the maximum extension (video clock) [s]

IMAGE_WIDTH, IMAGE_HEIGHT = 960, 540   # synthetic video frame [pixel]
MARKER_LEFT_PX = 200                   # left edge of the marker at x = 0 [pixel]
MARKER_TOP_PX = 250                    # top edge of the marker [pixel]
MARKER_BORDER_PX = 8                   # white border around the marker [pixel]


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


def _marker_size_px():
    """Side length of the drawn marker image incl. white border [pixel]."""
    return int(config.MARKER_LENGTH_M * PX_PER_M) + 2 * MARKER_BORDER_PX


def _marker_left_px(x):
    """Left edge of the marker image [pixel] for the positions x [m]."""
    return (MARKER_LEFT_PX + x * PX_PER_M).astype(int)


def _marker_visible(x):
    """True where the whole marker is inside the image (else it is not drawn)."""
    left = _marker_left_px(x)
    return (left >= 0) & (left + _marker_size_px() <= IMAGE_WIDTH)


def _simulate_imu():
    """IMU signals of the simulated start: (t, acc (N, 3), gyro (N, 3)), IMU clock."""
    t_imu = np.arange(0, DURATION + TRUE_OFFSET, 1 / IMU_RATE)   # IMU clock
    t_true = t_imu - TRUE_OFFSET                                  # same moments on the video clock
    # acceleration = 2nd derivative of the position
    a_forward = np.gradient(np.gradient(sled_position(t_true), t_true), t_true)
    noise = np.random.default_rng(0).normal(0, 0.05, (6, len(t_imu)))

    acc = np.column_stack([a_forward + noise[0],     # x axis points forward
                           noise[1],
                           9.81 + noise[2]])         # z axis points up -> gravity
    gyro = np.column_stack([noise[3],
                            0.03 * a_forward + noise[4],   # sled pitches a little
                            noise[5]])
    return t_imu, acc, gyro


def make_demo_measurement():
    """
    Return the simulated start as a SynchronizedMeasurement, without writing
    or tracking a video. The event times are known exactly from the simulation.
    """
    t_video = np.arange(0, DURATION, 1 / FPS)
    x = sled_position(t_video)
    visible = _marker_visible(x)
    # Like the real tracker: NaN in frames where the marker is not in the image
    x = np.where(visible, x, np.nan)
    y = np.where(visible, 0.0, np.nan)      # the sled moves horizontally only
    video = VideoTrack(t=t_video, x=x, y=y, fps=FPS)

    t_imu, acc, gyro = _simulate_imu()
    imu = ImuData(t=t_imu, acc=acc, gyro=gyro)

    return SynchronizedMeasurement(video=video, imu=imu,
                                   t_video_event=T_EXTENSION,
                                   t_imu_event=T_EXTENSION + TRUE_OFFSET)


def generate_demo_data(folder):
    """Write demo_video.mp4 and demo_imu.csv into folder and return their paths."""
    os.makedirs(folder, exist_ok=True)

    # ---- video --------------------------------------------------------------
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICTIONARY)
    marker_px = int(config.MARKER_LENGTH_M * PX_PER_M)
    marker = cv2.aruco.generateImageMarker(aruco_dict, config.MARKER_ID, marker_px)
    # The detector needs a white border around the marker
    b = MARKER_BORDER_PX
    marker = cv2.copyMakeBorder(marker, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
    marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    size = marker.shape[0]

    video_path = os.path.join(folder, "demo_video.mp4")
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), FPS,
                             (IMAGE_WIDTH, IMAGE_HEIGHT))
    t_video = np.arange(0, DURATION, 1 / FPS)
    x = sled_position(t_video)
    for left, visible in zip(_marker_left_px(x), _marker_visible(x)):
        frame = np.full((IMAGE_HEIGHT, IMAGE_WIDTH, 3), 180, np.uint8)   # grey background
        if visible:                                                      # only draw if inside the image
            frame[MARKER_TOP_PX:MARKER_TOP_PX + size, left:left + size] = marker
        writer.write(frame)
    writer.release()

    # ---- IMU ----------------------------------------------------------------
    t_imu, acc, gyro = _simulate_imu()
    imu = pd.DataFrame({
        "time": t_imu,
        "ax": acc[:, 0], "ay": acc[:, 1], "az": acc[:, 2],
        "gx": gyro[:, 0], "gy": gyro[:, 1], "gz": gyro[:, 2],
    })
    imu_path = os.path.join(folder, "demo_imu.csv")
    imu.to_csv(imu_path, index=False)

    return {"video": video_path, "imu": imu_path}
