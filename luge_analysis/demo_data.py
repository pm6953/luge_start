"""
demo_data.py
============

Generate SYNTHETIC test data (video + IMU CSV) of a luge start.

Why?
    As long as no real recording exists, we still want to test the complete
    pipeline. The big advantage of synthetic data is that we KNOW the true
    answer (the true time offset between camera and IMU), so we can check
    whether the synchronisation really works.

What is simulated?
    * 0 ... 1.5 s      sled at rest
    * 1.5 ... ~4.9 s   rocking back and forth with growing amplitude
    * ~4.9 s           maximum extension (rearmost position, v = 0)
    * afterwards       explosive pull: acceleration up to ~12 m/s^2,
                       the sled leaves the camera view after ~1 s

    The video shows a sled with the ArUco marker 42 (side view).
    The IMU "was started 2.35 s before the camera", i.e. the true offset is
    t_imu = t_video + 2.35 s.  The IMU file uses phyphox-like column names
    with small sampling jitter, noise and sensor bias.
"""

from __future__ import annotations

import json
import os
from typing import Dict

import cv2
import numpy as np
import pandas as pd

from . import config

# --- parameters of the simulation --------------------------------------------
TRUE_OFFSET_S = 2.35       # t_imu = t_video + TRUE_OFFSET_S
VIDEO_FPS = 60.0
VIDEO_SIZE = (960, 540)    # width, height [pixel]
PX_PER_M = 250.0           # image scale of the synthetic camera
REST_X_M = 0.9             # rest position of the marker from the left border [m]
IMU_FS = 200.0             # IMU sampling rate [Hz]

T_ROCK_START = 1.5         # start of the rocking motion [s]
ROCK_FREQ = 0.8            # rocking frequency [Hz]
ROCK_AMPLITUDE = 0.30      # amplitude of the last swing [m]
# The maximum extension is the 3rd minimum of the sine: sin(...) = -1
T_EXTENSION = T_ROCK_START + (0.75 + 2) / ROCK_FREQ    # = 4.9375 s
PULL_PEAK_ACC = 12.0       # peak acceleration of the pull [m/s^2]
PULL_RISE_S = 0.15         # time from extension to the acceleration peak
PULL_FALL_S = 0.45         # time for the acceleration to fall back to 0
VIDEO_DURATION_S = T_EXTENSION + 1.6


def _smoothstep(u: np.ndarray) -> np.ndarray:
    """Smooth ramp 0 -> 1 with zero slope at both ends."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def simulate_motion(t: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Forward position / velocity / acceleration of the sled on a FINE time grid
    ``t`` (true time = video clock). Returns a dict with x, v, a, y.
    """
    dt = t[1] - t[0]
    omega = 2 * np.pi * ROCK_FREQ

    # --- rocking: x = A(t) * sin(omega (t - t0)), amplitude grows smoothly ----
    amplitude = ROCK_AMPLITUDE * _smoothstep((t - T_ROCK_START) / (T_EXTENSION - T_ROCK_START))
    x = np.where(t >= T_ROCK_START, amplitude * np.sin(omega * (t - T_ROCK_START)), 0.0)

    # --- pull: prescribe the acceleration and integrate ----------------------
    # At the extension the rocking acceleration is A*omega^2. The pull
    # acceleration starts from this value (continuous) and rises to the peak.
    a0 = ROCK_AMPLITUDE * omega ** 2
    tau = t - T_EXTENSION
    a_pull = np.zeros_like(t)
    rise = (tau >= 0) & (tau < PULL_RISE_S)
    fall = (tau >= PULL_RISE_S) & (tau < PULL_RISE_S + PULL_FALL_S)
    a_pull[rise] = a0 + (PULL_PEAK_ACC - a0) * np.sin(np.pi / 2 * tau[rise] / PULL_RISE_S)
    a_pull[fall] = PULL_PEAK_ACC * np.cos(np.pi / 2 * (tau[fall] - PULL_RISE_S) / PULL_FALL_S) ** 2

    after = tau >= 0
    v_pull = np.cumsum(a_pull * after) * dt                 # v = 0 at the extension
    x_pull = -ROCK_AMPLITUDE + np.cumsum(v_pull) * dt        # x = -A at the extension
    x = np.where(after, x_pull, x)

    # Derivatives on the fine grid (accurate enough for a 2 kHz grid)
    v = np.gradient(x, dt)
    a = np.gradient(v, dt)

    # Small vertical motion (sled bounces a little) [m]
    # (smoothly switched on, so that there is no kink in the signal)
    y = 0.01 * np.sin(2 * np.pi * 1.7 * t) * _smoothstep((t - T_ROCK_START) / 0.5)
    a_y = np.gradient(np.gradient(y, dt), dt)
    return {"x": x, "v": v, "a": a, "y": y, "a_y": a_y}


# =============================================================================
# Video
# =============================================================================
def _open_writer(path_mp4: str, fps: float, size):
    """Open a video writer; fall back to MJPG/AVI if mp4 is not supported."""
    writer = cv2.VideoWriter(path_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if writer.isOpened():
        return writer, path_mp4
    path_avi = os.path.splitext(path_mp4)[0] + ".avi"
    writer = cv2.VideoWriter(path_avi, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("Could not create a video writer (mp4v / MJPG).")
    return writer, path_avi


def render_video(path: str, motion_fine: Dict[str, np.ndarray], t_fine: np.ndarray) -> str:
    """Draw a simple side view of the sled with the ArUco marker on it."""
    width, height = VIDEO_SIZE
    marker_px = int(round(config.MARKER_LENGTH_M * PX_PER_M))
    border = max(4, marker_px // 6)  # white quiet zone around the marker (required!)
    aruco_dict = cv2.aruco.getPredefinedDictionary(config.ARUCO_DICTIONARY)
    marker = cv2.aruco.generateImageMarker(aruco_dict, config.MARKER_ID, marker_px)
    patch = cv2.copyMakeBorder(marker, border, border, border, border,
                               cv2.BORDER_CONSTANT, value=255)
    patch = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
    ph, pw = patch.shape[:2]

    # Static background: sky, ice track and start handles
    background = np.full((height, width, 3), (200, 190, 170), np.uint8)
    track_y = int(height * 0.72)
    cv2.rectangle(background, (0, track_y), (width, height), (235, 235, 235), -1)
    cv2.line(background, (0, track_y), (width, track_y), (120, 120, 120), 3)
    handle_x = int(REST_X_M * PX_PER_M) + 40
    cv2.rectangle(background, (handle_x - 6, track_y - 140), (handle_x + 6, track_y), (60, 60, 60), -1)

    writer, path = _open_writer(path, VIDEO_FPS, (width, height))
    rng = np.random.default_rng(1)
    # Camera noise: generating new random numbers for every frame is slow, so
    # we pre-compute a few noise images and cycle through them.
    noise_images = [rng.normal(0, 4, (height, width, 3)).astype(np.int16) for _ in range(6)]
    n_frames = int(VIDEO_DURATION_S * VIDEO_FPS)
    for k in range(n_frames):
        t = k / VIDEO_FPS
        x = np.interp(t, t_fine, motion_fine["x"])
        y = np.interp(t, t_fine, motion_fine["y"])
        frame = background.copy()

        # Marker centre in pixels
        cx = int(round((REST_X_M + x) * PX_PER_M))
        cy = int(round(track_y - 90 - y * PX_PER_M))

        # Sled body (below the marker)
        cv2.rectangle(frame, (cx - 110, cy + 40), (cx + 110, cy + 75), (40, 40, 160), -1)
        cv2.line(frame, (cx - 120, track_y - 4), (cx + 125, track_y - 4), (30, 30, 30), 5)

        # Paste the marker patch (clipped at the image border)
        x0, y0 = cx - pw // 2, cy - ph // 2
        xa, ya = max(x0, 0), max(y0, 0)
        xb, yb = min(x0 + pw, width), min(y0 + ph, height)
        if xa < xb and ya < yb:
            frame[ya:yb, xa:xb] = patch[ya - y0:yb - y0, xa - x0:xb - x0]

        # A bit of camera noise makes the test more realistic
        noise = noise_images[k % len(noise_images)]
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.putText(frame, f"synthetic demo  t_video = {t:5.2f} s", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        writer.write(frame)
    writer.release()
    return path


# =============================================================================
# IMU
# =============================================================================
def make_imu_csv(path: str, motion_fine: Dict[str, np.ndarray], t_fine: np.ndarray) -> None:
    """Sample the motion like an IMU and save it with phyphox-like column names."""
    rng = np.random.default_rng(2)
    # IMU clock starts TRUE_OFFSET_S before the video clock
    t_true = np.arange(-TRUE_OFFSET_S, VIDEO_DURATION_S + 1.0, 1.0 / IMU_FS)
    t_true = t_true + rng.normal(0, 0.0004, t_true.shape)      # sampling jitter
    t_imu = t_true + TRUE_OFFSET_S

    a_fwd = np.interp(t_true, t_fine, motion_fine["a"], left=0.0)
    v_fwd = np.interp(t_true, t_fine, motion_fine["v"], left=0.0)
    a_vert = np.interp(t_true, t_fine, motion_fine["a_y"], left=0.0)

    n = len(t_true)
    data = {
        "Time (s)": t_imu,
        # x axis points forward, z axis up (gravity), small bias + noise
        "Acceleration x (m/s^2)": a_fwd + 0.05 + rng.normal(0, 0.08, n),
        "Acceleration y (m/s^2)": 0.3 * np.sin(2 * np.pi * 3 * t_true) * (np.abs(v_fwd) > 0.05)
                                  + rng.normal(0, 0.08, n),
        "Acceleration z (m/s^2)": config.GRAVITY + a_vert + rng.normal(0, 0.08, n),
        # The sled pitches slightly with the velocity changes
        "Gyroscope x (rad/s)": rng.normal(0, 0.01, n),
        "Gyroscope y (rad/s)": 0.04 * a_fwd + rng.normal(0, 0.01, n),
        "Gyroscope z (rad/s)": 0.05 * np.sin(2 * np.pi * 1.1 * t_true) * (t_true > T_ROCK_START)
                               + rng.normal(0, 0.01, n),
    }
    pd.DataFrame(data).to_csv(path, index=False, float_format="%.6f")


def generate_demo_data(out_dir: str) -> Dict[str, str]:
    """
    Create demo_video.mp4, demo_imu.csv and ground_truth.json in ``out_dir``.
    Returns the paths as a dict {"video": ..., "imu": ..., "ground_truth": ...}.
    """
    os.makedirs(out_dir, exist_ok=True)
    t_fine = np.arange(0.0, VIDEO_DURATION_S + 1.0, 1 / 2000.0)
    motion = simulate_motion(t_fine)

    video_path = render_video(os.path.join(out_dir, "demo_video.mp4"), motion, t_fine)
    imu_path = os.path.join(out_dir, "demo_imu.csv")
    make_imu_csv(imu_path, motion, t_fine)

    truth = {
        "true_offset_s": TRUE_OFFSET_S,
        "t_extension_video_s": T_EXTENSION,
        "t_extension_imu_s": T_EXTENSION + TRUE_OFFSET_S,
        "note": "t_imu = t_video + true_offset_s",
    }
    truth_path = os.path.join(out_dir, "ground_truth.json")
    with open(truth_path, "w", encoding="utf-8") as f:
        json.dump(truth, f, indent=2)

    return {"video": video_path, "imu": imu_path, "ground_truth": truth_path}
