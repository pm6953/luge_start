"""
synchronization.py
==================

Bring the video signal and the IMU signal onto ONE common time axis.

The problem
-----------
Camera and IMU are started by hand, independently of each other. Each device
has its own clock that starts at 0 when the recording starts:

    video clock:  0 ----------- t_video_event ------------>
    IMU clock:    0 ------------------- t_imu_event ------->
                  (IMU was started earlier -> event happens "later" on its clock)

The physical event (maximum extension) happens at ONE real moment, so

    offset = t_imu_event - t_video_event         (t_imu = t_video + offset)

The common (synchronised) time axis
-----------------------------------
We define t_sync = 0 at the maximum extension, which is a natural reference
for a start analysis (negative times = preparation / rocking, positive times =
pull and push-off):

    t_sync(video sample) = t_video - t_video_event
    t_sync(IMU sample)   = t_imu - offset - t_video_event

Optional refinement by cross-correlation
----------------------------------------
The event-based offset depends on detecting one single point in each signal.
As a cross-check we also compare the WHOLE shape of the forward acceleration:
the video acceleration (2nd derivative of the marker position) and the IMU
acceleration should look the same. We shift the IMU signal in small steps
around the event-based offset and pick the shift with the highest correlation
coefficient. If both methods agree within a few milliseconds, the
synchronisation can be trusted.

Additionally, a manual correction (slider in the GUI) can be added on top.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from . import config
from .event_detection import (ImuEvent, VideoEvent, detect_imu_max_extension,
                              detect_video_max_extension)
from .imu_processing import SIGNAL_KEYS, ImuData, forward_acceleration
from .video_tracking import VideoTrack


@dataclass
class SyncResult:
    video_event: VideoEvent
    imu_event: ImuEvent
    offset_event: float                 # event-based offset [s]
    offset_xcorr: Optional[float]       # cross-correlation offset [s] (None if failed)
    xcorr_coeff: Optional[float]        # correlation coefficient at the best lag
    use_xcorr: bool                     # use the cross-correlation offset?
    manual_correction: float            # additional manual shift [s]
    forward_axis: str
    forward_sign: int

    @property
    def offset(self) -> float:
        """The offset that is finally used: t_imu = t_video + offset."""
        base = self.offset_event
        if self.use_xcorr and self.offset_xcorr is not None:
            base = self.offset_xcorr
        return base + self.manual_correction

    def video_to_sync(self, t_video):
        """Convert video clock times into the common time axis."""
        return np.asarray(t_video) - self.video_event.t

    def imu_to_sync(self, t_imu):
        """Convert IMU clock times into the common time axis."""
        return np.asarray(t_imu) - self.offset - self.video_event.t


# =============================================================================
# Cross-correlation
# =============================================================================
def cross_correlation_offset(track: VideoTrack, imu: ImuData, axis: str, sign: int,
                             initial_offset: float,
                             max_lag: float = config.XCORR_MAX_LAG_S,
                             fs: float = config.XCORR_RESAMPLE_HZ
                             ) -> Tuple[Optional[float], Optional[float]]:
    """
    Find the offset that maximises the correlation between the video
    acceleration and the IMU forward acceleration.

    Returns (offset, correlation coefficient) or (None, None) if not possible.
    """
    if track.ax is None:
        return None, None
    valid = ~np.isnan(track.ax)
    if valid.sum() < 10:
        return None, None

    # IMU forward acceleration, filtered a bit stronger so that it has a
    # similar smoothness as the (Savitzky-Golay smoothed) video acceleration.
    a_imu = forward_acceleration(imu, axis, sign, cutoff_hz=config.XCORR_LOWPASS_HZ)

    # Common, regular time grid on the VIDEO clock
    tv = track.t
    t_grid = np.arange(tv[valid][0], tv[valid][-1], 1.0 / fs)
    a_vid = np.interp(t_grid, tv[valid], track.ax[valid])
    # Do not use grid points that lie inside a gap of the video track
    grid_valid = np.interp(t_grid, tv, valid.astype(float)) > 0.99

    best_offset, best_r = None, -np.inf
    for lag in np.arange(-max_lag, max_lag + 1e-9, 1.0 / fs):
        offset = initial_offset + lag
        t_imu = t_grid + offset               # the same moments on the IMU clock
        use = grid_valid & (t_imu >= imu.t[0]) & (t_imu <= imu.t[-1])
        if use.sum() < 0.5 * fs:              # need at least 0.5 s of overlap
            continue
        a_i = np.interp(t_imu[use], imu.t, a_imu)
        a_v = a_vid[use]
        if np.std(a_i) == 0 or np.std(a_v) == 0:
            continue
        r = np.corrcoef(a_v, a_i)[0, 1]       # Pearson correlation coefficient
        if r > best_r:
            best_r, best_offset = r, offset

    if best_offset is None:
        return None, None
    return float(best_offset), float(best_r)


# =============================================================================
# Main function
# =============================================================================
def synchronize(track: VideoTrack, imu: ImuData,
                axis: str = config.IMU_FORWARD_AXIS,
                sign: int = config.IMU_FORWARD_SIGN,
                use_xcorr: bool = False,
                manual_correction: float = 0.0) -> SyncResult:
    """
    Detect the events in both signals and compute the time offset.
    """
    video_event = detect_video_max_extension(track)
    imu_event = detect_imu_max_extension(imu, axis, sign)
    offset_event = imu_event.t - video_event.t

    # The cross-correlation is always computed (it is cheap), so that the GUI
    # can show both results side by side.
    try:
        offset_xcorr, r = cross_correlation_offset(track, imu, axis, sign, offset_event)
    except Exception:          # never let the optional refinement crash the app
        offset_xcorr, r = None, None

    return SyncResult(video_event=video_event, imu_event=imu_event,
                      offset_event=offset_event, offset_xcorr=offset_xcorr,
                      xcorr_coeff=r, use_xcorr=use_xcorr,
                      manual_correction=manual_correction,
                      forward_axis=axis, forward_sign=sign)


def build_synchronized_table(track: VideoTrack, imu: ImuData,
                             sync: SyncResult) -> pd.DataFrame:
    """
    One table with all signals on the IMU time base (the IMU has the higher
    sampling rate). The video position is interpolated to the IMU samples;
    where no video data exists the value is NaN.
    """
    t_sync = sync.imu_to_sync(imu.t)
    table = {"t_sync_s": t_sync, "t_imu_s": imu.t}

    for key in SIGNAL_KEYS:
        unit = "m_s2" if key.startswith("a") else "rad_s"
        table[f"{key}_{unit}"] = imu.filtered[key]
    table["a_forward_m_s2"] = forward_acceleration(imu, sync.forward_axis, sync.forward_sign)

    # Video signals: video clock -> sync time, then interpolate to IMU samples
    t_video_sync = sync.video_to_sync(track.t)
    for name, values in (("x_video_m", track.x_m), ("y_video_m", track.y_m),
                         ("a_video_m_s2", track.ax)):
        valid = ~np.isnan(values)
        out = np.full_like(t_sync, np.nan)
        if valid.sum() >= 2:
            out = np.interp(t_sync, t_video_sync[valid], values[valid])
            # NaN outside the video and inside gaps of the track
            inside = np.interp(t_sync, t_video_sync, valid.astype(float),
                               left=0.0, right=0.0) > 0.99
            out[~inside] = np.nan
        table[name] = out

    return pd.DataFrame(table)


def summary_text(track: VideoTrack, imu: ImuData, sync: SyncResult) -> str:
    """Human readable summary of the analysis (shown in the GUI / console)."""
    ve, ie = sync.video_event, sync.imu_event
    lines = [
        "VIDEO",
        f"  file                 : {track.video_path}",
        f"  frames / fps         : {track.n_frames} / {track.fps:.2f} Hz",
        f"  marker detection rate: {100 * track.detection_rate:.1f} %",
        f"  scale                : {1000 * track.metres_per_px:.3f} mm/pixel",
        f"  direction of travel  : {'right' if track.forward_sign > 0 else 'left'} in image",
        f"  max extension        : t_video = {ve.t:.3f} s  (frame {ve.frame_index}),"
        f" x = {100 * ve.x_m:.1f} cm",
        "",
        "IMU",
        f"  file                 : {imu.source_path}",
        f"  sampling rate        : {imu.fs:.1f} Hz,  duration {imu.t[-1]:.2f} s",
        f"  forward axis         : {'-' if sync.forward_sign < 0 else '+'}{sync.forward_axis}",
        f"  pull peak            : t_imu = {ie.t_peak:.3f} s,  a = {ie.a_peak:.2f} m/s^2",
        f"  max extension        : t_imu = {ie.t:.3f} s  ({ie.method})",
        "",
        "SYNCHRONISATION   (t_imu = t_video + offset)",
        f"  offset (event based) : {sync.offset_event:+.4f} s",
    ]
    if sync.offset_xcorr is not None:
        lines.append(f"  offset (cross-corr.) : {sync.offset_xcorr:+.4f} s"
                     f"   (r = {sync.xcorr_coeff:.3f},"
                     f" difference {1000 * (sync.offset_xcorr - sync.offset_event):+.1f} ms)")
    else:
        lines.append("  offset (cross-corr.) : not available")
    lines += [
        f"  manual correction    : {1000 * sync.manual_correction:+.0f} ms",
        f"  USED OFFSET          : {sync.offset:+.4f} s"
        f"   ({'cross-correlation' if sync.use_xcorr and sync.offset_xcorr is not None else 'event based'}"
        f"{' + manual' if sync.manual_correction else ''})",
        "",
        "  Common time axis: t_sync = 0 s at the maximum extension.",
    ]
    if imu.warnings:
        lines += ["", "WARNINGS"] + [f"  - {w}" for w in imu.warnings]
    return "\n".join(lines)
