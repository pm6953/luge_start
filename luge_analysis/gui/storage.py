"""
storage.py                        Owner: Pia
==========

Save and load a measurement ("Save measurement" button).
No Tkinter here.

Every saved measurement gets its OWN folder with a unique name
(name + date + time) and three files:

    results/test_7_2026-11-27_10-30-05/
        report.pdf   the report for the coach: overview, key figures, all plots,
                     video frames (see report.py)
        data.npz     the synchronized signals + markers + event times, in ONE file.
                     Needed so that the measurement can be opened again ("[saved] ..."
                     in the Recording list).
                     (numpy format: np.load("data.npz") in Python)
        video.mp4    an unchanged copy of the original video (same extension as the
                     original). The frames still fit the saved signals exactly, and the
                     measurement stays complete when the original file is moved or deleted.

A saved measurement is loaded WITHOUT tracking the video again (fast).
Measurements saved before the video was copied only know the path of the original
video; it is used if the file still exists.

Older saved measurements (CSV files + info.json) can still be loaded.
"""

import json
import os
import re
import shutil
from datetime import datetime

import numpy as np
import pandas as pd

from .. import config
from ..models import ImuData, SynchronizedMeasurement, VideoTrack
from .report import write_report

DATA_FILE = "data.npz"
REPORT_FILE = "report.pdf"
VIDEO_FILE = "video"           # + extension of the original, e.g. video.mp4

# older format (before data.npz): only read, never written
OLD_INFO_FILE = "info.json"
OLD_VIDEO_SIGNALS_FILE = "video_signals.csv"
OLD_IMU_SIGNALS_FILE = "imu_signals.csv"
OLD_MARKERS_FILE = "markers.csv"
OLD_CSV_ENCODING = "utf-8-sig"


def _safe_name(name):
    """Only letters, digits, - and _ (usable as folder name on every system)."""
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return name or "measurement"


def save_measurement(root_folder, name, measurement, video_path=None, markers=(),
                     extra_info=None):
    """
    Save report.pdf, data.npz and a copy of the video into a new folder inside
    root_folder and return its path.
        measurement  SynchronizedMeasurement
        video_path   original video file (copied into the folder; None = no video)
        markers      list of {"t_sync": float, "label": str}
        extra_info   dict with more information (e.g. source files, warnings)
    If something goes wrong, the half-written folder is deleted again.
    """
    now = datetime.now()
    folder = os.path.join(root_folder, f"{_safe_name(name)}_{now:%Y-%m-%d_%H-%M-%S}")
    os.makedirs(folder, exist_ok=False)     # never overwrite an older measurement
    try:
        _write_measurement(folder, now, name, measurement, video_path, markers, extra_info)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return folder


def _write_measurement(folder, now, name, measurement, video_path, markers, extra_info):
    # ---- copy of the video (unchanged, so every frame still fits the signals) ----
    video_file = None
    if video_path is not None and os.path.isfile(video_path):
        video_file = VIDEO_FILE + os.path.splitext(video_path)[1].lower()
        shutil.copy2(video_path, os.path.join(folder, video_file))

    info = {
        "name": name,
        "saved_at": now.isoformat(timespec="seconds"),
        "t_video_event": measurement.t_video_event,
        "t_imu_event": measurement.t_imu_event,
        "offset": measurement.offset,
        "fps": measurement.video.fps,
        "video_file": video_file,     # the copy in this folder (None = no video)
        "video_path": os.path.abspath(video_path) if video_path else None,   # original
        **(extra_info or {}),
    }
    video, imu = measurement.video, measurement.imu
    np.savez_compressed(
        os.path.join(folder, DATA_FILE),
        video_t=video.t, video_x=video.x, video_y=video.y,
        imu_t=imu.t, imu_acc=imu.acc, imu_gyro=imu.gyro,
        marker_t_sync=np.array([m["t_sync"] for m in markers], dtype=float),
        marker_label=np.array([m["label"] for m in markers], dtype=str),
        info=np.array(json.dumps(info, ensure_ascii=False)))

    write_report(os.path.join(folder, REPORT_FILE), measurement, markers, info,
                 video_path=os.path.join(folder, video_file) if video_file else None)


def find_saved_measurements(root_folder):
    """Folders in root_folder that contain a saved measurement, newest first."""
    if not os.path.isdir(root_folder):
        return []
    folders = [os.path.join(root_folder, f) for f in os.listdir(root_folder)
               if os.path.isfile(os.path.join(root_folder, f, DATA_FILE))
               or os.path.isfile(os.path.join(root_folder, f, OLD_INFO_FILE))]
    return sorted(folders, key=os.path.getmtime, reverse=True)


def load_measurement(folder):
    """
    Load a folder written by save_measurement.
    Returns (measurement, video_path or None, markers, info).
    """
    if not os.path.isfile(os.path.join(folder, DATA_FILE)):
        return _load_old_format(folder)

    with np.load(os.path.join(folder, DATA_FILE)) as data:
        info = json.loads(str(data["info"]))
        video = VideoTrack(t=data["video_t"], x=data["video_x"], y=data["video_y"],
                           fps=info.get("fps", float("nan")))
        imu = ImuData(t=data["imu_t"], acc=data["imu_acc"], gyro=data["imu_gyro"])
        markers = [{"t_sync": float(t), "label": str(label)}
                   for t, label in zip(data["marker_t_sync"], data["marker_label"])]
    measurement = SynchronizedMeasurement(video=video, imu=imu,
                                          t_video_event=float(info["t_video_event"]),
                                          t_imu_event=float(info["t_imu_event"]))
    return measurement, _saved_video_path(folder, info), markers, info


def _saved_video_path(folder, info):
    """
    The copy in the folder; for older measurements the original file, or a file with
    the same name in the video folder (e.g. after data/Video_recordings -> data/video).
    None = no video.
    """
    candidates = []
    if info.get("video_file"):
        candidates.append(os.path.join(folder, info["video_file"]))
    if info.get("video_path"):
        candidates.append(info["video_path"])
        candidates.append(os.path.join(config.VIDEO_FOLDER, os.path.basename(info["video_path"])))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None                       # video moved or deleted -> only the plots


def _load_old_format(folder):
    """Load a measurement saved before data.npz (CSV files + info.json + video copy)."""
    with open(os.path.join(folder, OLD_INFO_FILE), encoding="utf-8") as file:
        info = json.load(file)
    v = pd.read_csv(os.path.join(folder, OLD_VIDEO_SIGNALS_FILE), encoding=OLD_CSV_ENCODING)
    i = pd.read_csv(os.path.join(folder, OLD_IMU_SIGNALS_FILE), encoding=OLD_CSV_ENCODING)
    video = VideoTrack(t=v["t"].to_numpy(), x=v["x"].to_numpy(), y=v["y"].to_numpy(),
                       fps=info.get("fps", float("nan")))
    imu = ImuData(t=i["t"].to_numpy(), acc=i[["ax", "ay", "az"]].to_numpy(),
                  gyro=i[["gx", "gy", "gz"]].to_numpy())
    measurement = SynchronizedMeasurement(video=video, imu=imu,
                                          t_video_event=float(info["t_video_event"]),
                                          t_imu_event=float(info["t_imu_event"]))
    markers = []
    markers_path = os.path.join(folder, OLD_MARKERS_FILE)
    if os.path.isfile(markers_path):
        table = pd.read_csv(markers_path, keep_default_na=False, encoding=OLD_CSV_ENCODING)
        markers = [{"t_sync": float(t), "label": str(label)}
                   for t, label in zip(table["t_sync"], table["label"])
                   if np.isfinite(float(t))]
    return measurement, _saved_video_path(folder, info), markers, info
