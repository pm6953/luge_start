"""
report.py                         Owner: Pia
=========

PDF report of a measurement (written by "Save measurement" as report.pdf)
and the drawing of the analysis plots, which the Analysis tab of the GUI
uses as well (so the PDF looks the same as the GUI).
No Tkinter here.

Pages of the report (A4 landscape):
    1  overview: name, date, files, synchronization, key figures, markers
    2  synchronized signals: x, y (camera), a_x..a_z, w_x..w_z (IMU)
    3  analysis: velocity over time, position x, forward acceleration
    4  video frames at t = 0 (maximum extension) and at every marker
"""

import math
import textwrap

import cv2
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from .analysis import PLOT_RANGE_S, analyze_start, format_value, key_figures
from .synchronization import movement_time_range

A4_LANDSCAPE = (11.69, 8.27)     # inch
MAX_FRAMES = 6                   # video frames on page 4
MARKER_TEXT_BOX = dict(facecolor="white", edgecolor="purple", alpha=0.85, pad=1.5)


# =============================================================================
# Plot helpers (also used by the GUI)
# =============================================================================
def draw_markers(axes, markers, label_ax=None):
    """Purple dotted line per marker in every axes, label in label_ax."""
    for m in markers:
        for ax in axes:
            ax.axvline(m["t_sync"], color="purple", linestyle=":", linewidth=1.5)
        if label_ax is not None:
            label_ax.text(m["t_sync"], 0.98, " " + m["label"],
                          transform=label_ax.get_xaxis_transform(), rotation=90,
                          va="top", ha="right", fontsize=8, color="purple",
                          zorder=10, bbox=MARKER_TEXT_BOX)


def draw_analysis(ax_vel, ax_pos, ax_acc, r, markers=()):
    """Velocity (large), position and forward acceleration of a StartAnalysis r."""
    # ---- velocity over time (main plot) ----------------------------------------
    ax_vel.plot(r.t_video, r.v_video, color="tab:orange", linewidth=2,
                label="velocity (video)")
    ax_vel.plot(r.t_imu, r.v_imu, color="tab:blue", alpha=0.8,
                label="velocity (IMU, from t = 0)")
    if np.isfinite(r.v_max_video):
        ax_vel.plot(r.t_v_max_video, r.v_max_video, "o", color="tab:orange",
                    label=f"max {r.v_max_video:.2f} m/s")
    if np.isfinite(r.v_zero_pass_video):
        ax_vel.plot(r.t_zero_pass, r.v_zero_pass_video, "s", color="green",
                    label=f"at x = 0: {r.v_zero_pass_video:.2f} m/s")
    ax_vel.set_ylabel("velocity [m/s]")
    ax_vel.set_title("Velocity of the start  (t = 0: maximum extension)")

    # ---- position and acceleration (for orientation) ---------------------------
    ax_pos.plot(r.t_video, r.x_video, color="tab:orange", label="position x (video)")
    ax_pos.set_ylabel("x [m]")
    ax_acc.plot(r.t_imu, r.a_forward, color="tab:blue", label="forward acceleration (IMU)")
    ax_acc.set_ylabel("a [m/s²]")
    ax_acc.set_xlabel("synchronized time [s]")

    axes = (ax_vel, ax_pos, ax_acc)
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0, color="red", linestyle="--",
                   label="max extension (t = 0)" if ax is ax_vel else None)
        if np.isfinite(r.t_zero_pass):
            ax.axvline(r.t_zero_pass, color="green", linestyle=":",
                       label="x = 0 passage" if ax is ax_vel else None)
    draw_markers(axes, markers, label_ax=ax_vel)
    for ax in axes:
        ax.legend(loc="best", fontsize=8)

    # ---- show the interesting part around the start ----------------------------
    start = max(r.t_imu[0], r.t_video[0], PLOT_RANGE_S[0])
    end = min(r.t_imu[-1], r.t_video[-1], PLOT_RANGE_S[1])
    if start < end:
        ax_acc.set_xlim(start, end)
        for ax, t, values in ((ax_vel, r.t_video, r.v_video), (ax_acc, r.t_imu, r.a_forward)):
            inside = (t >= start) & (t <= end) & np.isfinite(values)
            if inside.any():
                low, high = values[inside].min(), values[inside].max()
                if ax is ax_vel:          # the IMU velocity must fit as well
                    v = r.v_imu[np.isfinite(r.v_imu)]
                    if len(v):
                        low, high = min(low, v.min()), max(high, v.max())
                pad = 0.1 * (high - low + 1e-9)
                ax.set_ylim(low - pad, high + pad)


def draw_signals(ax_pos, ax_acc, ax_gyro, measurement, markers=()):
    """All synchronized signals, like the Measurement tab of the GUI."""
    video, imu = measurement.video, measurement.imu
    t_v, t_i = measurement.video_t_sync, measurement.imu_t_sync
    for ax, t, data, names, ylabel in (
            (ax_pos, t_v, np.column_stack([video.x, video.y]), ("x", "y"), "position [m]"),
            (ax_acc, t_i, imu.acc, ("a_x", "a_y", "a_z"), "acceleration [m/s²]"),
            (ax_gyro, t_i, imu.gyro, ("ω_x", "ω_y", "ω_z"), "angular velocity [rad/s]")):
        for k, name in enumerate(names):
            ax.plot(t, data[:, k], label=name)
        ax.axvline(0, color="red", linestyle="--", label="max extension (t = 0)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    draw_markers((ax_pos, ax_acc, ax_gyro), markers, label_ax=ax_pos)
    for ax in (ax_pos, ax_acc, ax_gyro):
        ax.legend(loc="upper left", fontsize=8)
    ax_pos.set_title("Synchronized signals  (t = 0: maximum extension)")
    ax_gyro.set_xlabel("synchronized time [s]")
    start, end = movement_time_range(t_v, video.x, t_i)      # only the interesting part
    if start < end:
        ax_gyro.set_xlim(start, end)


# =============================================================================
# PDF report
# =============================================================================
def _overview_page(measurement, result, markers, info):
    fig = Figure(figsize=A4_LANDSCAPE)
    fig.text(0.05, 0.94, f"Luge start measurement: {info.get('name', '')}",
             fontsize=18, weight="bold")
    lines = [
        f"Saved: {info.get('saved_at', '')}",
        f"Video file: {info.get('source_video') or '–'}",
        f"IMU file: {info.get('source_imu') or '–'}",
        "",
        f"Maximum extension on the video clock: {measurement.t_video_event:.3f} s",
        f"Maximum extension on the IMU clock: {measurement.t_imu_event:.3f} s",
        f"Clock offset IMU − video: {measurement.offset:.3f} s",
    ]
    for warning in info.get("sync_warnings", []):
        lines.append(f"Warning: {warning}")
    lines = [textwrap.shorten(line, 150, placeholder=" ...") for line in lines]
    fig.text(0.05, 0.88, "\n".join(lines), fontsize=9, va="top", family="monospace")

    # key figures as a table
    ax = fig.add_axes([0.05, 0.12, 0.6, 0.45])
    ax.axis("off")
    ax.set_title("Key figures", loc="left", fontsize=12, weight="bold")
    cells = [[q, format_value(v, u), u, s] for q, v, u, s in key_figures(result)]
    table = ax.table(cellText=cells, colLabels=["Quantity", "Value", "Unit", "Source"],
                     colWidths=[0.56, 0.26, 0.09, 0.09], loc="upper left", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)

    # markers
    ax = fig.add_axes([0.70, 0.12, 0.26, 0.45])
    ax.axis("off")
    ax.set_title("Markers", loc="left", fontsize=12, weight="bold")
    text = "\n".join(f"{m['t_sync']:+.3f} s   {m['label']}" for m in markers) or "no markers"
    ax.text(0, 1, text, va="top", fontsize=9, family="monospace", transform=ax.transAxes)

    note = ("t = 0: maximum extension (rearmost point). x = 0: start position of the sled. "
            "Velocity (video) = derivative of the marker position; velocity (IMU) = forward "
            "acceleration integrated from t = 0 with v = 0 (only right if t = 0 really is the "
            "rearmost point). '–' = no data, e.g. marker not visible at that moment.")
    fig.text(0.05, 0.04, textwrap.fill(note, 170), fontsize=8, color="gray")
    return fig


def _frames_page(measurement, markers, video_path):
    """Video frames at t = 0 and at the markers (None if there is no video file)."""
    if video_path is None:
        return None
    moments = [(0.0, "max extension (t = 0)")] + [(m["t_sync"], m["label"]) for m in markers]
    moments = moments[:MAX_FRAMES]
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        return None
    fig = Figure(figsize=A4_LANDSCAPE, layout="constrained")
    fig.suptitle("Video frames", fontsize=14, weight="bold")
    axes = np.atleast_1d(fig.subplots(math.ceil(len(moments) / 3), 3)).ravel()
    t_video = measurement.video_t_sync
    try:
        for ax, (t_sync, label) in zip(axes, moments):
            frame_index = int(np.argmin(np.abs(t_video - t_sync)))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if ok:
                ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ax.set_title(f"t = {t_sync:+.2f} s   {label}", fontsize=10)
        for ax in axes:
            ax.axis("off")
    finally:
        capture.release()
    return fig


def write_report(pdf_path, measurement, markers=(), info=None, video_path=None):
    """Write the PDF report of a SynchronizedMeasurement to pdf_path."""
    info = info or {}
    result = analyze_start(measurement)

    pages = [_overview_page(measurement, result, markers, info)]

    fig = Figure(figsize=A4_LANDSCAPE, layout="constrained")
    draw_signals(*fig.subplots(3, 1, sharex=True), measurement, markers)
    pages.append(fig)

    fig = Figure(figsize=A4_LANDSCAPE, layout="constrained")
    axes = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    draw_analysis(*axes, result, markers)
    pages.append(fig)

    frames = _frames_page(measurement, markers, video_path)
    if frames is not None:
        pages.append(frames)

    with PdfPages(pdf_path) as pdf:
        for page in pages:
            pdf.savefig(page)
    return pdf_path
