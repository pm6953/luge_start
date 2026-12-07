# Analysing the filtered IMU-data from imu_processing.py to detect important events:
#   detect_imu_event  -> the MAXIMUM EXTENSION (rearmost position of the sled), used for the synchronization
#   detect_imu_peak   -> the highest forward acceleration (during the pull), only for comparison
#
# Run the test at the bottom from the project folder with:
#   python -m luge_analysis.event_detection.imu

import numpy as np
from scipy.signal import butter, filtfilt

from .. import config


def _rest_phase(t):
    """True for the samples of the rest phase at the beginning (config.IMU_REST_DURATION_S)."""
    return t < t[0] + config.IMU_REST_DURATION_S


def forward_acceleration(imu):
    """Forward acceleration [m/s^2] with the offset removed (gravity part from the tilt).

    The forward axis and its sign are set in config.py (IMU_FORWARD_AXIS, IMU_FORWARD_SIGN).
    """
    t = np.asarray(imu["t"], dtype=float)
    a = config.IMU_FORWARD_SIGN * np.asarray(imu[config.IMU_FORWARD_AXIS], dtype=float)

    # Offset = mean of the acceleration in the resting phase at the beginning
    return a - a[_rest_phase(t)].mean()


def detect_imu_peak(imu):
    """Return the time [s] (IMU clock) of the biggest forward acceleration (during the pull).

    NOT the maximum extension: that comes earlier, see detect_imu_event."""
    t = np.asarray(imu["t"], dtype=float)
    a = forward_acceleration(imu)

    i_event = int(np.argmax(a))     # index of the highest value
    return float(t[i_event])


def max_forward_acceleration(imu):
    """Return the highest forward acceleration [m/s^2] (offset removed, during the pull)."""
    return float(np.max(forward_acceleration(imu)))


def forward_velocity(imu):
    """Forward velocity [m/s] = integral of the forward acceleration over time (trapezoidal rule),
    WITHOUT the slow drift.

    Integrating an acceleration sums up every small error: a tiny offset, or gravity leaking into
    the forward axis when the sled tilts, gives a velocity that keeps growing (up to 1-2 m/s
    in the recordings test_7 - test_9). The rocking and the pull are much faster than this drift,
    so a high-pass filter (config.IMU_VELOCITY_HIGHPASS_HZ) removes the drift and keeps the movement.
    """
    return _remove_drift(_integrate(imu), imu["t"])


def _integrate(imu):
    """Plain integral of the forward acceleration (still with drift)."""
    t = np.asarray(imu["t"], dtype=float)
    a = forward_acceleration(imu)
    v = np.zeros_like(t)
    v[1:] = np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(t))
    return v


def _remove_drift(v, t, mirror_end=False):
    """High-pass filter (config.IMU_VELOCITY_HIGHPASS_HZ, forward and backward = no time shift).

    mirror_end=True: the signal is continued at both ends with its mirror image (instead of the
    default point-mirrored continuation). Use it when the signal is cut off in the middle of a
    movement, so that the filter does not continue the movement and distort the end.
    """
    t = np.asarray(t, dtype=float)
    fs = 1.0 / np.median(np.diff(t))
    b, a_coef = butter(2, config.IMU_VELOCITY_HIGHPASS_HZ / (fs / 2), btype="high")
    if mirror_end:
        return filtfilt(b, a_coef, v, padtype="even", padlen=min(len(v) - 1, int(10 * fs)))
    return filtfilt(b, a_coef, v)


def detect_imu_event(imu):
    """Return the time [s] (IMU clock) of the MAXIMUM EXTENSION = the rearmost position of the sled.

    This is the event for the synchronization with the video: there the video signal x(t) has its
    minimum. At the rearmost position the sled stops moving backward and starts moving forward,
    so the forward VELOCITY (forward_velocity) changes from negative to positive:
      1. the final pull = the biggest forward acceleration (smoothed over IMU_PULL_SMOOTH_S);
         this does not need any integration, so it is not affected by drift,
      2. the event is the LAST moment before the pull where the velocity goes from - to +,
         but only if the sled really moved backward before it and forward after it
         (not just noise around zero),
      3. the exact time is found by linear interpolation between the two samples.
    The biggest forward acceleration itself (detect_imu_peak) is NOT this moment - it comes later.
    (The zero crossing of the ACCELERATION is not this moment either: there the sled moves
    backward fastest, which is earlier than the rearmost position.)

    Raises ValueError with a readable message if no event can be found
    (the GUI shows this message in a pop-up window).
    """
    t = np.asarray(imu["t"], dtype=float)
    if len(t) < 10 or np.isnan(np.asarray(imu[config.IMU_FORWARD_AXIS], dtype=float)).any():
        raise ValueError(f"IMU: too few samples or missing values (NaN) in {config.IMU_FORWARD_AXIS}.")
    rest = _rest_phase(t)
    if rest.sum() < 3 or rest.all():
        raise ValueError(f"IMU: the recording must start with the sled at rest for "
                         f"{config.IMU_REST_DURATION_S} s (IMU_REST_DURATION_S in config.py).")

    i_start = int(np.argmax(~rest))                     # first sample after the rest phase
    dt = np.median(np.diff(t))

    # 1. the pull: biggest forward acceleration (smoothed, so a single spike does not count)
    n = max(1, int(round(config.IMU_PULL_SMOOTH_S / dt)))
    a_smooth = np.convolve(forward_acceleration(imu), np.ones(n) / n, mode="same")
    i_pull = int(np.argmax(a_smooth))
    if i_pull <= i_start:
        raise ValueError("IMU: the biggest forward acceleration is in the rest phase at the start - "
                         "is the IMU mounted the other way round? Check IMU_FORWARD_AXIS / "
                         "IMU_FORWARD_SIGN in config.py.")

    # 2. velocity without drift, only UP TO the pull: the big, lasting speed of the pull would
    #    otherwise disturb the filtered velocity before it (that is where we look for the event)
    v = _remove_drift(_integrate(imu)[:i_pull + 1], t[:i_pull + 1], mirror_end=True)

    window = max(1, int(round(config.IMU_EVENT_WINDOW_S / dt)))

    best = None
    for c in range(i_start, min(i_pull, len(t) - 1)):
        if not (v[c] < 0 <= v[c + 1]):                  # not a change from backward to forward
            continue
        fastest_back = v[max(i_start, c - window):c + 1].min()
        fastest_fwd = v[c + 1:c + 1 + window].max()
        if fastest_back <= -config.IMU_EVENT_MIN_BACK_SPEED_MS and fastest_fwd >= config.IMU_EVENT_MIN_FWD_SPEED_MS:
            best = c                                    # keep the LAST valid one

    if best is None:
        raise ValueError("IMU: no backward movement followed by the forward pull found. Check that the "
                         "recording starts with the sled at rest, or lower IMU_EVENT_MIN_BACK_SPEED_MS "
                         "in config.py.")

    return float(t[best] + (0.0 - v[best]) * (t[best + 1] - t[best]) / (v[best + 1] - v[best]))


# Runs only when this file is started directly (not when it is imported) - TEST
if __name__ == "__main__":
    import pandas as pd
    import matplotlib.pyplot as plt

    filtered_file = f"{config.IMU_FOLDER}/test_6_filtered.csv"     # file used for this test

    # Read the filtered file and put it into the format of the project: {"t", "ax", ...}
    table = pd.read_csv(filtered_file)
    imu = {column: table[column].to_numpy() for column in table.columns}

    t_event = detect_imu_event(imu)
    t_peak = detect_imu_peak(imu)
    a = forward_acceleration(imu)
    v = forward_velocity(imu)
    print(f"maximum extension (rearmost position) at t = {t_event:.2f} s")
    print(f"biggest forward acceleration at t = {t_peak:.2f} s")
    print(f"max forward velocity = {v.max():.2f} m/s at t = {imu['t'][np.argmax(v)]:.2f} s")

    # Plot
    plt.plot(imu["t"], a, label="forward acceleration (filtered, offset removed)")
    plt.axvline(t_event, color="red", linestyle="--", label=f"maximum extension: {t_event:.2f} s")
    plt.axvline(t_peak, color="orange", linestyle="--", label=f"biggest acceleration: {t_peak:.2f} s")
    plt.plot(t_peak, a[np.argmax(a)], "o", color="orange")            # dot on the peak
    plt.xlabel("time [s]")
    plt.ylabel("a [m/s²]")
    plt.title("IMU event detection")
    plt.legend()

    # Velocity plot (second window)
    plt.figure()
    plt.plot(imu["t"], v, label="forward velocity")
    plt.axvline(t_event, color="red", linestyle="--", label="maximum extension")
    plt.xlabel("time [s]")
    plt.ylabel("v [m/s]")
    plt.title("Forward velocity (integrated acceleration)")
    plt.legend()
    plt.show()
