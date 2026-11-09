"""
imu_processing.py
=================

Load IMU data (accelerations a_x, a_y, a_z and angular velocities
w_x, w_y, w_z) from a CSV file and prepare it for the event detection.

Because we do not know yet which sensor / app will produce the CSV file, the
loader is deliberately flexible:

    * the delimiter (",", ";", tab) is detected automatically,
    * a decimal comma (German Excel export: "9,81") is supported,
    * the columns are recognised by name (see config.COLUMN_ALIASES),
      e.g. phyphox: "Time (s)", "Acceleration x (m/s^2)", "Gyroscope x (rad/s)"
           Arduino: "time_ms", "ax", "ay", "az", "gx", "gy", "gz"
    * units are converted:  ms / us -> s,   g -> m/s^2,   deg/s -> rad/s
    * if the automatic detection fails you can pass the column mapping by hand
      (the GUI shows a dialog for that).

Processing steps:
    1. resample to a constant sampling rate (smartphones sample irregularly)
    2. zero-phase Butterworth low-pass filter (removes vibration / noise)
    3. remove the static offset (bias + gravity) measured while at rest
    4. integrate the forward acceleration to get a forward velocity
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.signal import butter, filtfilt

from . import config

# The 6 IMU channels we work with (+ time)
ACC_KEYS = ["ax", "ay", "az"]
GYR_KEYS = ["gx", "gy", "gz"]
SIGNAL_KEYS = ACC_KEYS + GYR_KEYS


# =============================================================================
# Data container
# =============================================================================
@dataclass
class ImuData:
    """IMU recording resampled to a constant sampling rate."""

    source_path: str
    t: np.ndarray                          # IMU clock [s], starts at 0
    fs: float                              # sampling rate [Hz]
    raw: Dict[str, np.ndarray]             # unfiltered signals (keys: ax..gz)
    filtered: Dict[str, np.ndarray]        # low-pass filtered signals
    column_mapping: Dict[str, Optional[str]] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def available(self, key: str) -> bool:
        """True if the channel exists in the CSV (otherwise it is all NaN)."""
        return key in self.raw and not np.all(np.isnan(self.raw[key]))


# =============================================================================
# Reading the CSV file
# =============================================================================
def read_csv_table(path: str) -> pd.DataFrame:
    """
    Read a CSV file with unknown delimiter and decimal separator.

    sep=None lets pandas "sniff" the delimiter. If the numbers then still are
    text (e.g. "9,81"), we try again with ";" as delimiter and "," as decimal.
    """
    df = pd.read_csv(path, sep=None, engine="python")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 2:
        df = pd.read_csv(path, sep=";", decimal=",")
    # Strip spaces around column names (" ax" -> "ax")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def normalize_column_name(name: str) -> str:
    """
    Make column names comparable:
        "Acceleration x (m/s^2)" -> "accelerationx"
        "Gyro_X [deg/s]"          -> "gyrox"
        "time_ms"                 -> "timems"
    """
    name = re.sub(r"\(.*?\)|\[.*?\]", "", str(name))   # remove "(unit)" / "[unit]"
    return re.sub(r"[^a-z0-9]", "", name.lower())


def guess_column_mapping(columns: List[str]) -> Dict[str, Optional[str]]:
    """
    Try to find the time / acceleration / gyroscope columns by their names.

    Returns a dict {"time": column or None, "ax": ..., ..., "gz": ...}.
    """
    normalized = {col: normalize_column_name(col) for col in columns}
    mapping: Dict[str, Optional[str]] = {}

    for key, aliases in config.COLUMN_ALIASES.items():
        found = None
        # 1) exact match with one of the known aliases
        for col, norm in normalized.items():
            if norm in aliases and col not in mapping.values():
                found = col
                break
        # 2) fuzzy fallback: e.g. "accelerometer_raw_x" -> contains "acc", ends with "x"
        if found is None and key != "time":
            axis = key[1]  # "x", "y" or "z"
            words = ("acc", "beschl") if key in ACC_KEYS else ("gyr", "omega", "angular", "rot", "dreh")
            for col, norm in normalized.items():
                if (any(w in norm for w in words) and norm.endswith(axis)
                        and col not in mapping.values()):
                    found = col
                    break
        # 3) time fallback: first column that contains "time"/"zeit"
        if found is None and key == "time":
            for col, norm in normalized.items():
                if "time" in norm or "zeit" in norm:
                    found = col
                    break
        mapping[key] = found
    return mapping


# =============================================================================
# Unit handling
# =============================================================================
def _time_scale(raw_name: str, values: np.ndarray, warnings: List[str]) -> float:
    """Return the factor that converts the time column to seconds."""
    name = raw_name.lower()
    if re.search(r"\bms\b|millis|_ms\b|\(ms\)|\[ms\]", name) or name.endswith("ms"):
        return 1e-3
    if re.search(r"\bus\b|micros|µs|_us\b|\(us\)|\[us\]", name):
        return 1e-6
    if re.search(r"\bns\b|_ns\b|\(ns\)|\[ns\]", name):
        return 1e-9
    # No unit in the name -> guess from the typical step size.
    # An IMU samples with > 2 Hz, so steps larger than 0.5 "units" can not be
    # seconds -> assume milliseconds.
    step = np.nanmedian(np.diff(values))
    if step > 0.5:
        warnings.append(
            f"Time column '{raw_name}' has no unit and a step size of {step:.3g}. "
            "Assuming milliseconds.")
        return 1e-3
    return 1.0


def _acc_scale(raw_name: str) -> float:
    """Factor to convert an acceleration column to m/s^2."""
    name = raw_name.lower()
    if re.search(r"\(g\)|\[g\]|_g\b|\bin g\b", name):
        return config.GRAVITY
    return 1.0


def _gyr_scale(raw_name: str) -> float:
    """Factor to convert an angular velocity column to rad/s."""
    name = raw_name.lower()
    if "deg" in name or "°" in name or "dps" in name:
        return np.pi / 180.0
    return 1.0


# =============================================================================
# Filtering helpers
# =============================================================================
def lowpass(signal: np.ndarray, fs: float, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """
    Zero-phase Butterworth low-pass filter.

    filtfilt runs the filter forwards AND backwards, so the filtered signal is
    NOT shifted in time. This is very important here, because a time shift
    would directly produce a synchronisation error!
    """
    if np.all(np.isnan(signal)):
        return signal.copy()
    nyquist = fs / 2.0
    cutoff = min(cutoff_hz, 0.9 * nyquist)       # cut-off must be below Nyquist
    b, a = butter(order, cutoff / nyquist, btype="low")
    return filtfilt(b, a, signal)


# =============================================================================
# Main loader
# =============================================================================
def load_imu_csv(path: str, mapping: Optional[Dict[str, Optional[str]]] = None) -> ImuData:
    """
    Load an IMU CSV file.

    Parameters
    ----------
    path : str
        CSV file.
    mapping : dict, optional
        {"time": "<column name>", "ax": "<column name>", ...}. Channels that are
        missing can be None. If not given, guess_column_mapping() is used.
    """
    df = read_csv_table(path)
    if mapping is None:
        mapping = guess_column_mapping(list(df.columns))

    warnings: List[str] = []
    if not mapping.get("time"):
        raise ValueError(
            "No time column found in the CSV file.\n"
            f"Columns in the file: {list(df.columns)}\n"
            "Select the columns by hand or add the name to config.COLUMN_ALIASES.")
    if not any(mapping.get(k) for k in SIGNAL_KEYS):
        raise ValueError(
            "No acceleration / gyroscope column found in the CSV file.\n"
            f"Columns in the file: {list(df.columns)}")

    # --- time axis ------------------------------------------------------------
    t_raw = pd.to_numeric(df[mapping["time"]], errors="coerce").to_numpy(float)
    t_raw = t_raw * _time_scale(mapping["time"], t_raw, warnings)

    # --- signals with unit conversion ----------------------------------------
    signals_raw: Dict[str, np.ndarray] = {}
    for key in SIGNAL_KEYS:
        col = mapping.get(key)
        if col:
            values = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
            scale = _acc_scale(col) if key in ACC_KEYS else _gyr_scale(col)
            signals_raw[key] = values * scale
        else:
            signals_raw[key] = np.full_like(t_raw, np.nan)
            warnings.append(f"Channel {key} not available in the CSV.")

    # --- clean up: remove rows without time, sort, remove duplicate times -----
    keep = ~np.isnan(t_raw)
    t_raw = t_raw[keep]
    signals_raw = {k: v[keep] for k, v in signals_raw.items()}
    order = np.argsort(t_raw, kind="stable")
    t_raw = t_raw[order]
    signals_raw = {k: v[order] for k, v in signals_raw.items()}
    unique = np.concatenate([[True], np.diff(t_raw) > 0])
    t_raw = t_raw[unique]
    signals_raw = {k: v[unique] for k, v in signals_raw.items()}
    if len(t_raw) < 10:
        raise ValueError("The IMU file contains less than 10 valid samples.")

    # --- resample to a constant rate -----------------------------------------
    # Filters and integration assume equally spaced samples. Smartphones (and
    # also many microcontroller loops) do not sample perfectly regularly, so
    # we interpolate onto a regular grid with the median sampling rate.
    fs = 1.0 / np.median(np.diff(t_raw))
    t0 = t_raw[0]
    t = np.arange(0.0, t_raw[-1] - t0, 1.0 / fs)
    raw: Dict[str, np.ndarray] = {}
    for key, values in signals_raw.items():
        valid = ~np.isnan(values)
        if valid.sum() >= 2:
            raw[key] = np.interp(t, t_raw[valid] - t0, values[valid])
        else:
            raw[key] = np.full_like(t, np.nan)

    filtered = {k: lowpass(v, fs, config.IMU_LOWPASS_CUTOFF_HZ) for k, v in raw.items()}

    return ImuData(source_path=path, t=t, fs=fs, raw=raw, filtered=filtered,
                   column_mapping=dict(mapping), warnings=warnings)


# =============================================================================
# Derived signals used for the event detection
# =============================================================================
def rest_mask(imu: ImuData, rest_s: float = config.IMU_REST_DURATION_S) -> np.ndarray:
    """Boolean mask of the samples in the initial rest period."""
    mask = imu.t <= imu.t[0] + rest_s
    if mask.sum() < 3:          # make sure there are a few samples
        mask[:3] = True
    return mask


def forward_acceleration(imu: ImuData, axis: str = config.IMU_FORWARD_AXIS,
                         sign: int = config.IMU_FORWARD_SIGN,
                         cutoff_hz: Optional[float] = None) -> np.ndarray:
    """
    Acceleration in the direction of travel with the static offset removed.

    While the sled is at rest the IMU still measures something (sensor bias
    and the part of gravity that falls onto this axis if the sensor is tilted).
    We take the mean during the rest period and subtract it, so that the
    result is the "real" acceleration of the sled.
    """
    if not imu.available(axis):
        raise ValueError(f"IMU channel '{axis}' is not available.")
    if cutoff_hz is None:
        a = imu.filtered[axis]
    else:
        a = lowpass(imu.raw[axis], imu.fs, cutoff_hz)
    a = sign * a
    return a - np.mean(a[rest_mask(imu)])


def forward_velocity(imu: ImuData, axis: str = config.IMU_FORWARD_AXIS,
                     sign: int = config.IMU_FORWARD_SIGN) -> np.ndarray:
    """
    Integrate the forward acceleration once -> forward velocity [m/s].

    The integration starts at 0 m/s, because the recording starts at rest.
    Note: integration accumulates small errors (drift), so this velocity is
    only reliable for a few seconds - which is enough for the start.
    """
    a = forward_acceleration(imu, axis, sign)
    return cumulative_trapezoid(a, imu.t, initial=0.0)
