"""
data_sources.py                   Owner: Pia
===============

The ONLY place where the GUI calls the other modules. Everything returned
from here is one of the types in models.py:
    load_video                  track_video            (Ines)
    load_imu                    filter_imu_csv         (Julius)
    synchronize_measurement     synchronize            (Ines)
    ines_sync_check             check_synchronization  (Ines) - the GUI only SHOWS it
    find_recordings             recordings in data/video + data/imu
"""

import os
import warnings

import numpy as np
import pandas as pd

from .. import config
from ..imu_processing import filter_imu_csv
from ..models import ImuData, SynchronizedMeasurement, VideoTrack
from ..synchronization import check_synchronization, synchronize
from ..video_tracking import track_video


# =============================================================================
# Data sources
# The ONLY place where the GUI calls the other modules. Everything returned
# from here is one of the types in models.py.
# =============================================================================
def load_video(path, progress_callback=None):
    """Video file -> VideoTrack  (uses track_video from Ines)."""
    track = track_video(path, progress_callback=progress_callback)
    t = np.asarray(track["t"], dtype=float)
    fps = track.get("fps")
    if fps is None and len(t) > 1:
        fps = 1.0 / np.median(np.diff(t))
    return VideoTrack(t=t, x=track["x"], y=track["y"],
                      fps=fps if fps is not None else float("nan"))


IMU_CHANNELS = ("t", "ax", "ay", "az", "gx", "gy", "gz")


def _is_filtered_imu_csv(path):
    """True if the file already has the project format  t, ax, ay, az, gx, gy, gz."""
    with open(path, encoding="utf-8") as file:
        header = file.readline().strip().split(",")
    return all(name in header for name in IMU_CHANNELS)


def load_imu(path):
    """
    IMU CSV file -> ImuData.
        *_filtered.csv (t, ax, ..., gz)  -> read directly
        raw Xsens DOT export             -> filter_imu_csv from Julius
                                            (saves <name>_filtered.csv next to the raw file)
    """
    if _is_filtered_imu_csv(path):
        table = pd.read_csv(path)
    else:
        try:
            table = filter_imu_csv(path, save=True)
        except PermissionError:      # folder is write-protected -> filter without saving
            table = filter_imu_csv(path, save=False)
    return ImuData(t=table["t"].to_numpy(),
                   acc=table[["ax", "ay", "az"]].to_numpy(),
                   gyro=table[["gx", "gy", "gz"]].to_numpy())


def _as_dicts(video, imu):
    """VideoTrack, ImuData -> the dictionaries that synchronization.py works with."""
    video_dict = {"t": video.t, "x": video.x, "y": video.y}
    imu_dict = {"t": imu.t}
    for i, axis in enumerate(("x", "y", "z")):
        imu_dict["a" + axis] = imu.acc[:, i]
        imu_dict["g" + axis] = imu.gyro[:, i]
    return video_dict, imu_dict


def synchronize_measurement(video, imu):
    """
    VideoTrack + ImuData -> (SynchronizedMeasurement, warning texts, sync check)
    (uses synchronize from Ines; the sync check: see ines_sync_check).
    Raises ValueError if the synchronization is not possible.
    """
    video_dict, imu_dict = _as_dicts(video, imu)
    # collect the warnings of the synchronization instead of printing them
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t_video_event, t_imu_event, _ = synchronize(video_dict, imu_dict)
    measurement = SynchronizedMeasurement(video=video, imu=imu,
                                          t_video_event=t_video_event,
                                          t_imu_event=t_imu_event)
    check = ines_sync_check(video_dict, imu_dict)
    # the warning of the check is shown in the sync check label, not twice in the status line
    texts = [str(w.message) for w in caught if str(w.message) not in check["warning"]]
    return measurement, texts, check


def check_measurement(measurement):
    """Sync check of an already synchronized measurement (e.g. a saved one), see ines_sync_check."""
    video_dict, imu_dict = _as_dicts(measurement.video, measurement.imu)
    video_dict["t_sync"] = measurement.video_t_sync
    imu_dict["t_sync"] = measurement.imu_t_sync
    return ines_sync_check(video_dict, imu_dict)


def ines_sync_check(video_dict, imu_dict):
    """
    The sync check of Ines: check_synchronization (synchronization.py). The GUI does
    NOT judge anything itself, it only shows what Ines' check returns:
        {"lag":         shift with the best match [s],
         "correlation": video velocity vs. IMU forward velocity (1 = perfect),
         "warning":     Ines' warning text, "" = her check found nothing wrong}
    Both dictionaries must already contain "t_sync".
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info = check_synchronization(video_dict, imu_dict)
    return {"lag": float(info["lag"]), "correlation": float(info["correlation"]),
            "warning": " ".join(str(w.message) for w in caught)}


def sync_check_text(check):
    """Ines' sync check -> (text, background colour) for the label in the Measurement tab."""
    if check is None:
        return "Sync check (Ines): not synchronized", "lightgray"
    r, lag = check.get("correlation", np.nan), check.get("lag", np.nan)
    if not np.isfinite(r) or not np.isfinite(lag):
        return "Sync check (Ines): could not be computed (too little common data)", "orange"
    values = f"correlation {r:.2f}, best shift {lag:+.2f} s"
    if check.get("warning"):
        return f"! Sync check (Ines): {check['warning']}  ({values})", "#ffd27f"
    return f"✓ Sync check (Ines): video and IMU fit  ({values})", "#a8e6a8"

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")


def find_recordings():
    """
    Saved recordings in the data folders, matched by file name:
        data/video/test_1.mp4  +  data/imu/test_1.csv  ->  "test_1"
    The raw IMU CSV is preferred (it is filtered when loading); if only
    test_1_filtered.csv exists, that one is used.
    Returns {name: {"video": path or None, "imu": path or None}}, sorted by name.
    """
    #!!!kann man das auch so machen wenn man uploaded das video und imus dass es automatisch so genannt wird mit der nächsten Zahl?
    recordings = {}

    def entry(name):
        return recordings.setdefault(name, {"video": None, "imu": None})

    if os.path.isdir(config.VIDEO_FOLDER):
        for file in os.listdir(config.VIDEO_FOLDER):
            name, ext = os.path.splitext(file)
            # ".<name>.recording.mp4" = a live recording that is still running -> not listed
            if ext.lower() in VIDEO_EXTENSIONS and not file.startswith("."):
                entry(name)["video"] = os.path.join(config.VIDEO_FOLDER, file)

    if os.path.isdir(config.IMU_FOLDER):
        files = sorted(f for f in os.listdir(config.IMU_FOLDER) if f.lower().endswith(".csv"))
        for file in files:
            name = os.path.splitext(file)[0]
            path = os.path.join(config.IMU_FOLDER, file)
            if name.endswith("_filtered"):
                name = name[:-len("_filtered")]
                if entry(name)["imu"] is None:      # only if there is no raw file
                    entry(name)["imu"] = path
            else:
                entry(name)["imu"] = path

    def sort_key(name):
        # test_2 before test_10
        prefix, _, number = name.rpartition("_")
        return (prefix, int(number)) if number.isdigit() else (name, -1)

    return {name: recordings[name] for name in sorted(recordings, key=sort_key)}


def recording_label(name, files):
    """Text in the list, e.g. 'test_3  (video only)'."""
    if files["video"] is None:
        return f"{name}  (IMU only)"
    if files["imu"] is None:
        return f"{name}  (video only)"
    return name
