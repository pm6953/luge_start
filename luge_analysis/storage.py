"""
storage.py                        Owner: Pia
==========

Save and load a complete measurement (video + signals + markers).
No Tkinter here.

Every saved measurement gets its OWN folder with a unique name
(name + date + time), e.g.

    data/saved/test_4_2026-11-22_21-30-05/
        video.mp4           copy of the original video (unchanged)
        video_signals.csv   t, t_sync, x, y              (one row per frame)
        imu_signals.csv     t, t_sync, ax, ay, az, gx, gy, gz   (one row per IMU sample)
        markers.csv         t_sync, label                (markers set in the GUI)
        analysis_results.csv  key figures of the Analysis tab (quantity, value, unit, source)
        report.pdf          overview, all plots and video frames (see report.py)
        info.json           event times, offset, fps, source files, date

    t       time on the own clock of the device [s]
    t_sync  synchronized time [s], t_sync = 0 = maximum extension

The CSV / JSON files can also be opened in Excel or Python (the CSV files are
written as "UTF-8 with BOM", so that Excel shows umlauts and "m/s²" correctly).
A saved measurement is loaded WITHOUT tracking the video again (fast).
"""

import json
import os
import re
import shutil
from datetime import datetime

import numpy as np
import pandas as pd

from .analysis import analyze_start, key_figures
from .models import ImuData, SynchronizedMeasurement, VideoTrack
from .report import write_report

INFO_FILE = "info.json"
VIDEO_SIGNALS_FILE = "video_signals.csv"
IMU_SIGNALS_FILE = "imu_signals.csv"
MARKERS_FILE = "markers.csv"
RESULTS_FILE = "analysis_results.csv"
REPORT_FILE = "report.pdf"
CSV_ENCODING = "utf-8-sig"


def _safe_name(name):
    """Only letters, digits, - and _ (usable as folder name on every system)."""
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return name or "measurement"


def save_measurement(root_folder, name, measurement, video_path=None, markers=(),
                     extra_info=None):
    """
    Save the measurement into a new folder inside root_folder and return its path.
        measurement  SynchronizedMeasurement
        video_path   original video file (copied), None = no video
        markers      list of {"t_sync": float, "label": str}
        extra_info   dict with more information for info.json (e.g. warnings)
    """
    now = datetime.now()
    folder = os.path.join(root_folder, f"{_safe_name(name)}_{now:%Y-%m-%d_%H-%M-%S}")
    os.makedirs(folder, exist_ok=False)     # never overwrite an older measurement

    video, imu = measurement.video, measurement.imu
    pd.DataFrame({"t": video.t, "t_sync": measurement.video_t_sync,
                  "x": video.x, "y": video.y}
                 ).to_csv(os.path.join(folder, VIDEO_SIGNALS_FILE), index=False,
                          encoding=CSV_ENCODING)
    pd.DataFrame({"t": imu.t, "t_sync": measurement.imu_t_sync,
                  "ax": imu.acc[:, 0], "ay": imu.acc[:, 1], "az": imu.acc[:, 2],
                  "gx": imu.gyro[:, 0], "gy": imu.gyro[:, 1], "gz": imu.gyro[:, 2]}
                 ).to_csv(os.path.join(folder, IMU_SIGNALS_FILE), index=False,
                          encoding=CSV_ENCODING)
    pd.DataFrame(list(markers), columns=["t_sync", "label"]
                 ).to_csv(os.path.join(folder, MARKERS_FILE), index=False,
                          encoding=CSV_ENCODING)
    pd.DataFrame(key_figures(analyze_start(measurement)),
                 columns=["quantity", "value", "unit", "source"]
                 ).to_csv(os.path.join(folder, RESULTS_FILE), index=False,
                          encoding=CSV_ENCODING)

    video_file = None
    if video_path is not None and os.path.isfile(video_path):
        video_file = "video" + os.path.splitext(video_path)[1].lower()
        shutil.copy2(video_path, os.path.join(folder, video_file))

    info = {
        "name": name,
        "saved_at": now.isoformat(timespec="seconds"),
        "t_video_event": measurement.t_video_event,
        "t_imu_event": measurement.t_imu_event,
        "offset": measurement.offset,
        "fps": video.fps,
        "video_file": video_file,
        **(extra_info or {}),
    }
    with open(os.path.join(folder, INFO_FILE), "w", encoding="utf-8") as file:
        json.dump(info, file, indent=2, ensure_ascii=False)

    # PDF with all plots (last, so the data is saved even if the PDF fails)
    write_report(os.path.join(folder, REPORT_FILE), measurement, markers, info,
                 video_path=os.path.join(folder, video_file) if video_file else None)
    return folder


def find_saved_measurements(root_folder):
    """Folders in root_folder that contain a saved measurement, newest first."""
    if not os.path.isdir(root_folder):
        return []
    folders = [os.path.join(root_folder, f) for f in os.listdir(root_folder)
               if os.path.isfile(os.path.join(root_folder, f, INFO_FILE))]
    return sorted(folders, key=os.path.getmtime, reverse=True)


def load_measurement(folder):
    """
    Load a folder written by save_measurement.
    Returns (measurement, video_path or None, markers, info).
    """
    with open(os.path.join(folder, INFO_FILE), encoding="utf-8") as file:
        info = json.load(file)
    v = pd.read_csv(os.path.join(folder, VIDEO_SIGNALS_FILE), encoding=CSV_ENCODING)
    i = pd.read_csv(os.path.join(folder, IMU_SIGNALS_FILE), encoding=CSV_ENCODING)

    video = VideoTrack(t=v["t"].to_numpy(), x=v["x"].to_numpy(), y=v["y"].to_numpy(),
                       fps=info.get("fps", float("nan")))
    imu = ImuData(t=i["t"].to_numpy(),
                  acc=i[["ax", "ay", "az"]].to_numpy(),
                  gyro=i[["gx", "gy", "gz"]].to_numpy())
    measurement = SynchronizedMeasurement(video=video, imu=imu,
                                          t_video_event=float(info["t_video_event"]),
                                          t_imu_event=float(info["t_imu_event"]))

    markers = []
    markers_path = os.path.join(folder, MARKERS_FILE)
    if os.path.isfile(markers_path):
        table = pd.read_csv(markers_path, keep_default_na=False, encoding=CSV_ENCODING)
        markers = [{"t_sync": float(t), "label": str(label)}
                   for t, label in zip(table["t_sync"], table["label"])
                   if np.isfinite(float(t))]

    video_path = None
    if info.get("video_file"):
        path = os.path.join(folder, info["video_file"])
        video_path = path if os.path.isfile(path) else None
    return measurement, video_path, markers, info
