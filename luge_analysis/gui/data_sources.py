"""
data_sources.py - loading and synchronizing for the GUI: the only GUI module that calls track_video,
filter_imu_csv, synchronize and check_synchronization. (Some GUI modules import a few helpers
directly: event_detection.imu, movement_time_range, the marker detector in live_recording.py.)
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
# Loading video and IMU
# =============================================================================
def load_video(path, progress_callback=None):
    """Video file -> VideoTrack  (uses track_video of video_tracking.py).

    progress_callback(frame, n_frames) is called for every frame (progress in the status line
    of the main window, or in the video panel of the Comparison tab).
    """
    track = track_video(path, progress_callback=progress_callback)
    t = np.asarray(track["t"], dtype=float)
    fps = track.get("fps")
    if fps is None and len(t) > 1:
        fps = 1.0 / np.median(np.diff(t))
    return VideoTrack(t=t, x=track["x"], y=track["y"],
                      fps=fps if fps is not None else float("nan"))


# Columns of an IMU file that is already filtered (the project format)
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
        raw Xsens DOT export             -> filter_imu_csv of imu_processing.py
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


# =============================================================================
# Synchronization and sync check
# =============================================================================
def _as_dicts(video, imu):
    """VideoTrack, ImuData -> the dictionaries that synchronization.py works with.

    video -> {"t", "x", "y"}
    imu   -> {"t", "ax", "ay", "az", "gx", "gy", "gz"}
    """
    video_dict = {"t": video.t, "x": video.x, "y": video.y}
    imu_dict = {"t": imu.t}
    for i, axis in enumerate(("x", "y", "z")):
        imu_dict["a" + axis] = imu.acc[:, i]
        imu_dict["g" + axis] = imu.gyro[:, i]
    return video_dict, imu_dict


def synchronize_measurement(video, imu):
    """
    VideoTrack + ImuData -> (SynchronizedMeasurement, warning texts, sync check)
    (uses synchronize of synchronization.py; the sync check: see run_sync_check).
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
    check = run_sync_check(video_dict, imu_dict)
    # the warning of the check is shown in the sync check label, not twice in the status line
    texts = [str(w.message) for w in caught if str(w.message) not in check["warning"]]
    return measurement, texts, check


def check_measurement(measurement):
    """Sync check of an already synchronized measurement (e.g. a saved one), see run_sync_check."""
    video_dict, imu_dict = _as_dicts(measurement.video, measurement.imu)
    # the common time axis comes from the measurement, no new synchronization
    video_dict["t_sync"] = measurement.video_t_sync
    imu_dict["t_sync"] = measurement.imu_t_sync
    return run_sync_check(video_dict, imu_dict)


def run_sync_check(video_dict, imu_dict):
    """
    Calls check_synchronization (synchronization.py) and returns its Python warnings
    as text under "warning" (instead of printing them). The GUI does
    NOT judge anything itself, it only shows what the check returns:
        {"lag":         shift with the best match [s],
         "correlation": video velocity vs. IMU forward velocity (1 = perfect),
         "warning":     warning text of the check, "" = the check found nothing wrong}
    Both dictionaries must already contain "t_sync".
    """
    # the check reports problems as warnings -> catch them and return them as text
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        info = check_synchronization(video_dict, imu_dict)
    return {"lag": float(info["lag"]), "correlation": float(info["correlation"]),
            "warning": " ".join(str(w.message) for w in caught)}


def sync_check_text(check):
    """Sync check -> (text, background colour) for the label in the Measurement tab.

    grey = not synchronized, orange = could not be computed,
    light orange = the check issued a warning, green = video and IMU fit.
    """
    if check is None:
        return "Sync check: not synchronized", "lightgray"
    r, lag = check.get("correlation", np.nan), check.get("lag", np.nan)
    if not np.isfinite(r) or not np.isfinite(lag):
        return "Sync check: could not be computed (too little common data)", "orange"
    values = f"correlation {r:.2f}, best shift {lag:+.2f} s"
    if check.get("warning"):
        return f"! Sync check: {check['warning']}  ({values})", "#ffd27f"
    return f"✓ Sync check: video and IMU fit  ({values})", "#a8e6a8"


# =============================================================================
# Recordings in the data folders (the "Recording" list)
# =============================================================================
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")


def find_recordings():
    """
    Saved recordings in the data folders, matched by file name:
        data/video/test_1.mp4  +  data/imu/test_1.csv  ->  "test_1"
    Upper / lower case does not matter for the matching (Test_13.mp4 + test_13.csv belong
    together); the name shown is the stem of the IMU file, or of the video if there is no IMU file.
    The raw IMU CSV is preferred (it is filtered when loading); if only
    test_1_filtered.csv exists, that one is used.
    Returns {name: {"video": path or None, "imu": path or None}}, sorted by name.
    The paths are the real file names (not changed).
    """
    recordings = {}      # stem in lower case -> {"name": shown name, "video": path, "imu": path}

    def entry(name):
        """The entry of this recording name (created empty if it does not exist yet)."""
        return recordings.setdefault(name.lower(), {"name": name, "video": None, "imu": None})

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
            if name.lower().endswith("_filtered"):
                name = name[:-len("_filtered")]
                if entry(name)["imu"] is None:      # only if there is no raw file
                    entry(name)["imu"] = path
                    entry(name)["name"] = name      # shown name: the IMU file's stem
            else:
                entry(name)["imu"] = path           # the raw file always wins
                entry(name)["name"] = name

    def sort_key(name):
        """Sort by prefix and NUMBER, so that test_2 comes before test_10."""
        prefix, _, number = name.rpartition("_")
        return (prefix, int(number)) if number.isdigit() else (name, -1)

    found = {r["name"]: {"video": r["video"], "imu": r["imu"]} for r in recordings.values()}
    return {name: found[name] for name in sorted(found, key=sort_key)}


def recording_label(name, files):
    """Text in the list, e.g. 'test_3  (video only)'."""
    if files["video"] is None:
        return f"{name}  (IMU only)"
    if files["imu"] is None:
        return f"{name}  (video only)"
    return name
