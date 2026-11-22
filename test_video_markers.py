"""
test_video_markers.py             Owner: Ines
=====================

Test for my part (two markers + synchronization) with SYNTHETIC data.
Run it from the project folder:

    python test_video_markers.py

It creates a video with TWO markers (same ID) on the sled and hides them on
purpose:
    1.0 - 1.1 s   both markers hidden (short gap)
    3.0 - 3.5 s   marker A hidden
    4.6 - 5.2 s   marker B hidden  (this includes the maximum extension at 4.94 s!)
Then it checks that the tracked x(t) still matches the true movement.
"""

import os
import tempfile

import cv2
import numpy as np
import pandas as pd

from luge_analysis import config
from luge_analysis.demo_data import FPS, PX_PER_M, DURATION, TRUE_OFFSET, sled_position, generate_demo_data
from luge_analysis.video_tracking import track_video
from luge_analysis.synchronization import synchronize

SPACING_PX = 160     # distance between the left edges of marker A and marker B


def make_two_marker_video(path):
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICTIONARY)
    marker_px = int(config.MARKER_LENGTH_M * PX_PER_M)
    marker = cv2.aruco.generateImageMarker(aruco_dict, config.MARKER_ID, marker_px)
    marker = cv2.copyMakeBorder(marker, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    marker = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    size = marker.shape[0]

    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (960, 540))
    t_video = np.arange(0, DURATION, 1 / FPS)
    for t, x in zip(t_video, sled_position(t_video)):
        frame = np.full((540, 960, 3), 180, np.uint8)
        left = int(200 + x * PX_PER_M)
        hide_a = (1.0 <= t < 1.1) or (3.0 <= t < 3.5)
        hide_b = (1.0 <= t < 1.1) or (4.6 <= t < 5.2)
        for start, hidden in ((left, hide_a), (left + SPACING_PX, hide_b)):
            if not hidden and 0 <= start and start + size <= 960:
                frame[250:250 + size, start:start + size] = marker
        writer.write(frame)
    writer.release()
    return t_video


with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "two_markers.mp4")
    t_video = make_two_marker_video(path)
    video = track_video(path)

    print(f"frames: {len(video['t'])}, detection rate: {video['detection_rate']:.0%}, "
          f"both markers: {video['pair_rate']:.0%}")
    print(f"measured marker distance: {video['marker_distance_m']:.3f} m "
          f"(true: {SPACING_PX / PX_PER_M:.3f} m)")
    print("warnings:", video["warnings"])

    # Compare with the true position, only where the marker is inside the image
    truth = sled_position(t_video)
    ok = ~np.isnan(video["x"]) & (truth < 2.5)
    error = np.abs(video["x"][ok] - truth[ok])
    print(f"max position error: {error.max() * 1000:.1f} mm, mean: {error.mean() * 1000:.1f} mm")
    # The synthetic marker is drawn with a whole number of pixels, so the scale is
    # about 1.3 % off - this grows with the distance. Allow 2 cm + 2 % of the distance.
    assert np.all(error < 0.02 + 0.02 * np.abs(truth[ok])), "tracking error too large"

    # Synchronization with the synthetic IMU file of demo_data.py
    demo = generate_demo_data(os.path.join(folder, "demo"))
    table = pd.read_csv(demo["imu"]).rename(columns={"time": "t"})
    imu = {c: table[c].to_numpy() for c in table.columns}
    t_v, t_i, offset = synchronize(video, imu)
    print(f"video event {t_v:.3f} s, IMU event {t_i:.3f} s, offset {offset:.3f} s (true: {TRUE_OFFSET} s)")
    print("sync check:", video["sync_info"])
print("OK")
