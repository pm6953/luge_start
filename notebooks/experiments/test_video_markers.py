"""
test_video_markers.py             Owner: Ines
=====================

Test of my part with SYNTHETIC data. Run it from the project folder:

    python test_video_markers.py

1) Two markers of the SAME size but DIFFERENT ID (A = ID 42 / DICT_6X6_250,
   B = ID 100 / DICT_ARUCO_ORIGINAL) on the sled, made difficult on purpose:
       1.0 - 1.1 s   both markers hidden               (short gap: interpolated)
       2.0 - 2.25 s  strong motion blur on everything  (detector fails: optical flow helps)
       2.6 - 2.9 s   a "hand" covers both markers      (too long: stays a gap)
       3.0 - 3.5 s   marker A hidden -> only B is seen
       4.6 - 5.2 s   marker B hidden -> only A is seen (includes the max. extension at 4.94 s)
   An annotated video "debug_test.mp4" is written to the current folder.
2) The synchronization: the maximum extension (rearmost position) must be found at
   the SAME moment in video and IMU, so the offset must be the true one (2.35 s).
   For comparison the old way (IMU: biggest acceleration) is printed too.
"""

import os
import tempfile

import cv2
import numpy as np
import pandas as pd

from luge_analysis import config
from luge_analysis.demo_data import FPS, PX_PER_M, DURATION, TRUE_OFFSET, T_EXTENSION, sled_position, generate_demo_data
from luge_analysis.event_detection import detect_imu_event, detect_video_event
from luge_analysis.event_detection.imu import detect_imu_peak
from luge_analysis.synchronization import crop_to_common_range, synchronize
from luge_analysis.video_tracking import track_video

# size used in this test (the real size goes into config.py)
config.MARKER_LENGTH_M = 0.18
config.VIDEO_FORWARD_SIGN = None    # auto-detect (the synthetic sled moves to the RIGHT)
B_DX_PX, B_DY_PX = 160, 20          # where B sits relative to A (left edges, pixels)


def make_marker(dictionary, marker_id):
    d = cv2.aruco.getPredefinedDictionary(dictionary)
    marker = cv2.aruco.generateImageMarker(d, marker_id, round(config.MARKER_LENGTH_M * PX_PER_M))
    marker = cv2.copyMakeBorder(marker, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
    return cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)


def make_video(path):
    marker_a = make_marker(config.ARUCO_DICTIONARY, config.MARKER_ID)
    marker_b = make_marker(config.MARKER_B_DICTIONARY, config.MARKER_B_ID)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (960, 540))
    t_video = np.arange(0, DURATION, 1 / FPS)
    for t, x in zip(t_video, sled_position(t_video)):
        frame = np.full((540, 960, 3), 180, np.uint8)
        left = int(200 + x * PX_PER_M)
        hide_a = (1.0 <= t < 1.1) or (3.0 <= t < 3.5)
        hide_b = (1.0 <= t < 1.1) or (4.6 <= t < 5.2)
        for marker, x0, y0, hidden in ((marker_a, left, 250, hide_a),
                                       (marker_b, left + B_DX_PX, 250 + B_DY_PX, hide_b)):
            h = marker.shape[0]
            if not hidden and 0 <= x0 and x0 + h <= 960:
                frame[y0:y0 + h, x0:x0 + h] = marker
        if 2.0 <= t < 2.25:
            frame = cv2.GaussianBlur(frame, (0, 0), 3.5)
        if 2.6 <= t < 2.9:
            frame[200:400, left - 20:left + 260] = 120          # the "hand"
        writer.write(frame)
    writer.release()
    return t_video


with tempfile.TemporaryDirectory() as folder:
    # ---------------------------------------------------------------- video tracking
    path = os.path.join(folder, "two_markers.mp4")
    t_video = make_video(path)
    video = track_video(path, debug_video_path=os.path.join(os.getcwd(), "debug_test.mp4"))

    print(f"frames: {len(video['t'])}, sled position known in {video['detection_rate']:.0%}, "
          f"both markers in {video['pair_rate']:.0%}, optical flow used in {video['tracked'].sum()} frames")
    size = round(config.MARKER_LENGTH_M * PX_PER_M)
    print(f"marker distance: {video['marker_distance_m']:.3f} m (true: {np.hypot(B_DX_PX, B_DY_PX) / PX_PER_M:.3f} m)")
    print("missing intervals:", [(round(a, 2), round(b, 2)) for a, b in video["missing_intervals"]])

    truth = sled_position(t_video)
    ok = ~np.isnan(video["x"]) & (truth < 2.0)           # compare while the markers are in the image
    error = np.abs(video["x"][ok] - truth[ok])
    print(f"position error: max {error.max() * 1000:.1f} mm, mean {error.mean() * 1000:.1f} mm")
    assert error.max() < 0.02, "tracking error larger than 2 cm"

    # one marker only: the position must still be right (a mixed-up marker would give ~0.6 m error)
    for a, b in ((3.0, 3.5), (4.6, 5.2)):
        part = ok & (t_video >= a) & (t_video < b)
        assert part.any() and np.abs(video["x"][part] - truth[part]).max() < 0.02, f"wrong position {a}-{b} s"
    blurred = (t_video >= 2.0) & (t_video < 2.25)
    assert video["tracked"][blurred].sum() > 5 and not np.isnan(video["x"][blurred]).any(), "blur not bridged"
    assert any(a < 2.7 < b for a, b in video["missing_intervals"]), "long gap not reported"

    # ---------------------------------------------------------------- the event in video and IMU
    demo = generate_demo_data(os.path.join(folder, "demo"))
    table = pd.read_csv(demo["imu"]).rename(columns={"time": "t"})
    imu = {c: table[c].to_numpy() for c in table.columns}

    t_video_event = detect_video_event(video)
    t_imu_extension = detect_imu_event(imu)        # Julius: rearmost position (velocity -> +)
    t_imu_peak = detect_imu_peak(imu)              # OLD way: biggest forward acceleration
    print(f"\nmaximum extension (true: video {T_EXTENSION:.3f} s, IMU {T_EXTENSION + TRUE_OFFSET:.3f} s)")
    print(f"  video:                          {t_video_event:.3f} s")
    print(f"  IMU, rearmost position (used):  {t_imu_extension:.3f} s")
    print(f"  IMU, biggest acceleration:      {t_imu_peak:.3f} s   <- a different moment, NOT used")
    assert abs(t_video_event - T_EXTENSION) < 0.03
    # the IMU event comes from an integrated (drift-filtered) velocity: only a first estimate,
    # the synchronization refines it (refine_offset)
    assert abs(t_imu_extension - (T_EXTENSION + TRUE_OFFSET)) < 0.3, "IMU event is not the rearmost position"

    # ---------------------------------------------------------------- synchronization
    t_v, t_i, offset = synchronize(video, imu)
    print(f"\noffset IMU - video: {offset:.3f} s (true: {TRUE_OFFSET} s)")
    print("fine adjustment:", video["sync_refinement"])
    print("sync check (should be lag ~ 0, correlation high):", video["sync_info"])
    assert abs(offset - TRUE_OFFSET) < 0.05, "offset is wrong"
    assert abs(t_i - (t_v + offset)) < 1e-9
    assert abs(video["sync_info"]["lag"]) <= 0.1

    video_view, imu_view, t_start, t_end = crop_to_common_range(video, imu)
    print(f"shown (both have data): {t_start:.2f} .. {t_end:.2f} s")
    assert not np.isnan(video_view["x"][0]) and not np.isnan(video_view["x"][-1])
print("\nOK")
