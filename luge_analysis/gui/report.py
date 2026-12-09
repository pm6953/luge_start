"""
report.py - writes the PDF report and draws the plots that the GUI uses as well.
"""

import math
import textwrap
from pathlib import Path

import cv2
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator

from .analysis import PLOT_RANGE_S, SEARCH_AFTER_S, analyze_start, format_value, key_figure_groups
from .data_sources import check_measurement
from ..event_detection.imu import detect_imu_event, detect_imu_peak, forward_acceleration
from ..synchronization import movement_time_range

A4_LANDSCAPE = (11.69, 8.27)     # inch
# Time range [s] of BOTH comparison plots (Comparison tab and its PDF page), t_sync axis.
# Starts 1 s before t₀ (the last backward swing), the same range as the Analysis plots (PLOT_RANGE_S).
COMPARISON_X_MIN_S = -1.0
COMPARISON_X_MAX_S = SEARCH_AFTER_S    # the a_x peak is searched until this time (analysis.py)
MAX_FRAMES = 6                   # video frames on page 4
# white box behind the marker labels, so they are readable on top of the curves
MARKER_TEXT_BOX = dict(facecolor="white", edgecolor="purple", alpha=0.85, pad=1.5)
# Start of the warning texts of synchronization.check_synchronization. Saved warnings that start like
# this are not shown in the report: the sync check is computed again there (saved ones may be outdated).
SYNC_CHECK_WARNING_STARTS = ("Video and IMU velocity do not match well",
                             "Video and IMU match best when shifted by")


# =============================================================================
# Plot helpers (also used by the GUI)
# =============================================================================
def draw_markers(axes, markers, label_ax=None, colour="purple", prefix=""):
    """
    Dotted line per marker in every axes, label in label_ax.
    markers: list of {"t_sync": time on the x axis of the plots [s], "label": text}
    colour / prefix: colour of the lines / text in front of every label (optional).
    Returns the drawn lines and texts (so that they can be removed again).
    """
    artists = []
    box = dict(MARKER_TEXT_BOX, edgecolor=colour)
    for m in markers:
        for ax in axes:
            artists.append(ax.axvline(m["t_sync"], color=colour, linestyle=":", linewidth=1.5))
        if label_ax is not None:
            # x in data coordinates, y = 0.98 of the axes height (get_xaxis_transform).
            # clip_on: a marker outside the shown time range (e.g. before -1 s in the Analysis
            # tab) has no visible line, so its label must not be drawn next to the plot either
            artists.append(label_ax.text(m["t_sync"], 0.98, " " + prefix + m["label"],
                                         transform=label_ax.get_xaxis_transform(), rotation=90,
                                         va="top", ha="right", fontsize=8, color=colour,
                                         zorder=10, bbox=box, clip_on=True))
    return artists


def draw_analysis(ax_vel, ax_pos, ax_acc, r, markers=()):
    """Velocity (large), position and forward acceleration of a StartAnalysis r.

    Used by the Analysis tab and page 3 of the PDF. Draws into three existing axes that
    share the x axis (synchronized time, t₀ = 0):
        ax_vel   IMU velocity with the key-figure points, ax_pos  video position x,
        ax_acc   forward acceleration a_x
        markers  list of {"t_sync", "label"}, drawn as purple dotted lines
    """
    # ---- velocity over time (main plot) ----------------------------------------
    ax_vel.plot(r.t_imu, r.v_imu, color="tab:blue", alpha=0.8,
                label="velocity (IMU)")
    # the values of the key figures table (IMU)
    if np.isfinite(r.v_zero_pass_imu):
        ax_vel.plot(r.t_zero_pass, r.v_zero_pass_imu, "s", color="green",
                    label=f"at x = 0: {r.v_zero_pass_imu:.2f} m/s")
    if np.isfinite(r.v_acc_end_imu):
        ax_vel.plot(r.t_acc_end, r.v_acc_end_imu, "D", color="tab:blue",
                    label=f"end of acceleration (max): {r.v_acc_end_imu:.2f} m/s")
    ax_vel.set_ylabel("velocity [m/s]")
    # title of the whole figure, not of ax_vel: the legend above ax_vel would cover an axes title
    # (the same as the Measurement tab, PlotStack.finish)
    ax_vel.figure.suptitle("Velocity of the start  (t₀ = 0: maximum extension)", fontsize=9)

    # ---- position and acceleration (for orientation) ---------------------------
    ax_pos.plot(r.t_video, r.x_video, color="tab:orange", label="position x (video)")
    ax_pos.set_ylabel("x [m]")
    ax_acc.plot(r.t_imu, r.a_forward, color="tab:blue", label="forward acceleration (IMU)")
    ax_acc.set_ylabel("a [m/s²]")
    ax_acc.set_xlabel("synchronized time [s]")

    # ---- lines and areas in all three plots (legend entry only once) -----------
    axes = (ax_vel, ax_pos, ax_acc)
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(0, color="red", linestyle="--",
                   label="t₀ max extension" if ax is ax_vel else None)
        if np.isfinite(r.t_acc_end):
            ax.axvspan(0, r.t_acc_end, color="tab:green", alpha=0.12,
                       label=f"acceleration phase ({r.t_acc_end:.2f} s)" if ax is ax_vel else None)
        for t_jump in r.tracking_jumps:
            ax.axvline(t_jump, color="#b00000", linewidth=0.8, alpha=0.6,
                       label="tracking jump" if ax is ax_pos and t_jump == r.tracking_jumps[0] else None)
        if np.isfinite(r.t_zero_pass):
            ax.axvline(r.t_zero_pass, color="green", linestyle=":",
                       label="x = 0 passage" if ax is ax_vel else None)
    draw_markers(axes, markers, label_ax=ax_vel)
    # velocity plot: legend ABOVE the plot in 3 columns, so it covers neither the curve, the two
    # markers nor the t₀ line (inside the plot, "lower right" and "upper left" covered them in the
    # Analysis tab for test_7, test_9, test_11, test_13, test_14)
    # compact spacing like the Measurement tab legend, so it fits the plot width at 900 x 600
    ax_vel.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=7, framealpha=0.85,
                  borderaxespad=0.2, borderpad=0.2, handlelength=1.0, handletextpad=0.3,
                  columnspacing=0.7)
    for ax in (ax_pos, ax_acc):
        ax.legend(loc="best", fontsize=8)

    # ---- show the interesting part around the start ----------------------------
    start = max(r.t_imu[0], r.t_video[0], PLOT_RANGE_S[0])
    end = min(r.t_imu[-1], r.t_video[-1], PLOT_RANGE_S[1])
    if start < end:
        ax_acc.set_xlim(start, end)          # sharex: applies to all three plots
        # Only the acceleration plot: y range from the values inside the shown time range
        # (+ 10 % margin). Velocity and position keep matplotlib's automatic y range.
        for ax, t, values in ((ax_acc, r.t_imu, r.a_forward),):
            inside = (t >= start) & (t <= end) & np.isfinite(values)
            if inside.any():
                low, high = values[inside].min(), values[inside].max()
                pad = 0.1 * (high - low + 1e-9)
                ax.set_ylim(low - pad, high + pad)


def imu_forward_signal(imu):
    """
    ImuData -> (forward acceleration [m/s²],
                time of the biggest forward acceleration [s],
                time of the maximum extension [s] or None if it is not found)
    Both times on the IMU clock (uses forward_acceleration, detect_imu_peak and
    detect_imu_event of event_detection/imu.py). Used for the event lines of the
    Measurement tab and of page 2 of the PDF.
    """
    imu_dict = {"t": imu.t, "ax": imu.acc[:, 0], "ay": imu.acc[:, 1], "az": imu.acc[:, 2]}
    try:
        t_extension = detect_imu_event(imu_dict)
    except ValueError:
        t_extension = None      # not found: the plot is shown without this line
    return forward_acceleration(imu_dict), detect_imu_peak(imu_dict), t_extension


# Name of the forward acceleration in the plot (checkbox and legend): a_x points in the
# direction of travel (IMU_FORWARD_AXIS in config.py)
ACC_FORWARD_NAME = "a_x (forward)"

# Which plots / signals of the Measurement tab are shown:
#   {plot key: list of visible signal names}, plot key missing or None = plot hidden.
# The GUI passes its current checkboxes (stored as "plot_view" when saving). This is only the
# fallback for older saved measurements without a stored plot view (not the start view of the GUI).
DEFAULT_PLOT_VIEW = {"camera": ["x"], "acc": [ACC_FORWARD_NAME], "gyro": None}


def plot_time_shift(measurement):
    """
    Plot time = t_sync - shift. The plot time starts at 0 at the start of the
    interesting part (shortly before the sled moves), like in the GUI.
    Returns the shift [s].
    """
    start, _end = movement_time_range(measurement.video_t_sync, measurement.video.x,
                                      measurement.imu_t_sync)
    return float(start)


def draw_signals(fig, measurement, markers=(), view=None):
    """
    The synchronized signals exactly like the Measurement tab of the GUI:
    same time axis (starts at 0), same event lines, only the plots and signals
    that are switched on in view (see DEFAULT_PLOT_VIEW).
    Used for page 2 of the PDF. Draws into the empty Figure fig; nothing is drawn
    if view switches off all plots.
    """
    view = DEFAULT_PLOT_VIEW if view is None else view
    video, imu = measurement.video, measurement.imu
    # synchronized time -> plot time (starts at 0), like in the Measurement tab
    shift = plot_time_shift(measurement)
    t_v = measurement.video_t_sync - shift
    t_i = measurement.imu_t_sync - shift
    _start, end = movement_time_range(measurement.video_t_sync, video.x, measurement.imu_t_sync)

    a_forward, t_peak, _t_extension = imu_forward_signal(imu)
    t_peak_plot = t_peak - measurement.t_imu_event - shift      # IMU clock -> plot time
    events = [(-shift, f"t₀ sync event ({-shift:.2f} s)", "red", "--"),
              (t_peak_plot, f"max. acceleration {a_forward.max():.1f} m/s² ({t_peak_plot:.2f} s)",
               "darkorange", "-.")]

    # (key, time axis, signals as columns, signal names, y label) - only the shown plots
    plots = [("camera", t_v, np.column_stack([video.x, video.y]), ("x", "y"), "position [m]"),
             ("acc", t_i, np.column_stack([a_forward, imu.acc[:, 1], imu.acc[:, 2]]),
              (ACC_FORWARD_NAME, "a_y", "a_z"), "acceleration [m/s²]"),
             ("gyro", t_i, imu.gyro, ("ω_x", "ω_y", "ω_z"), "angular velocity [°/s]")]
    plots = [p for p in plots if view.get(p[0]) is not None]
    if not plots:
        return
    axes = np.atleast_1d(fig.subplots(len(plots), 1, sharex=True))
    for ax, (key, t, data, names, ylabel) in zip(axes, plots):
        for k, name in enumerate(names):
            if name in view[key]:
                ax.plot(t, data[:, k], label=name)
        for event_time, label, color, style in events:
            ax.axvline(event_time, color=color, linestyle=style, linewidth=1.5, label=label)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
    shifted = [{"t_sync": m["t_sync"] - shift, "label": m["label"]} for m in markers]
    draw_markers(axes, shifted, label_ax=axes[0])
    axes[0].set_title("Video and IMU synchronized at t₀ (maximum extension)")
    axes[-1].set_xlabel("synchronized time [s]")
    if end - shift > 0:
        axes[-1].set_xlim(0, end - shift)     # only the interesting part, starts at 0


# Two runs in one plot (Comparison tab and its PDF page): colour, line style and marker of
# the maximum per run, so the runs can be told apart without colour too
RUN_COLOURS = {"A": "tab:blue", "B": "tab:orange"}
RUN_LINE_STYLES = {"A": "-", "B": "--"}
RUN_MAX_MARKERS = {"A": "o", "B": "s"}


def draw_comparison(ax_acc, ax_vel, runs, fontsize=8):
    """Forward acceleration and IMU velocity of two runs over t_sync, side by side.

    runs  {"A" / "B": (name, StartAnalysis)}; only the runs that are shown
    Both plots show the same time range COMPARISON_X_MIN_S ... COMPARISON_X_MAX_S, the y range
    comes only from the data inside it. Draws t₀, the maximum of a_x (the key figure max_acc,
    only if it lies inside the range) and one legend in ax_acc.
    The x label is set by the caller (one shared label in the GUI, see ComparisonTab).
    fontsize: size of the axis labels (ticks and legend 1 point smaller).
    Used by the Comparison tab and the comparison page of the PDF.
    """
    x_min, x_max = COMPARISON_X_MIN_S, COMPARISON_X_MAX_S
    for key, (name, r) in runs.items():
        colour, style = RUN_COLOURS[key], RUN_LINE_STYLES[key]
        ax_acc.plot(r.t_imu, r.a_forward, color=colour, linestyle=style, label=f"{key}: {name}")
        # the key figure of analyze_start, no own search; outside the range: not drawn
        if np.isfinite(r.max_acc) and x_min <= r.t_max_acc <= x_max:
            ax_acc.plot(r.t_max_acc, r.max_acc, RUN_MAX_MARKERS[key], color=colour,
                        markeredgecolor="black", markersize=6, zorder=4)
        ax_vel.plot(r.t_imu, r.v_imu, color=colour, linestyle=style)
    # two lines: in the GUI at 900 x 600 the axes are lower than "velocity [m/s]" in one line
    ax_acc.set_ylabel("a_x\n[m/s²]", fontsize=fontsize)
    ax_vel.set_ylabel("velocity\n[m/s]", fontsize=fontsize)
    for ax in (ax_acc, ax_vel):
        ax.tick_params(labelsize=fontsize - 1, pad=1)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="black", linewidth=0.8)
        if x_min <= 0.0 <= x_max:
            # clip_on=False + thicker: at x_min = 0 the line lies on the left frame of the plot
            ax.axvline(0, color="red", linestyle="--", linewidth=1.8, clip_on=False, zorder=3,
                       label="t₀ max extension" if ax is ax_acc else None)
        # the same t_sync range in both plots; ticks 0, 1, 2, ... (0.5 s for short ranges)
        ax.set_xlim(x_min, x_max)
        ax.xaxis.set_major_locator(MultipleLocator(1.0 if x_max - x_min > 2.0 else 0.5))
    # one legend for both plots (same colours and line styles), OUTSIDE to the right of the
    # velocity plot: inside, it covered the curves (the plots are low in the GUI at 900 x 600)
    handles, labels = ax_acc.get_legend_handles_labels()
    ax_vel.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0,
                  fontsize=fontsize - 1, handlelength=2.5, borderpad=0.3, labelspacing=0.2)

    # y range only from the data inside the shown time range (+ the zero line), 5 % margin
    for ax, signal in ((ax_acc, "a_forward"), (ax_vel, "v_imu")):
        values = [np.zeros(1)]                         # the zero line stays visible
        for _, r in runs.values():
            inside = (r.t_imu >= x_min) & (r.t_imu <= x_max)
            values.append(getattr(r, signal)[inside])
        values = np.concatenate(values)
        values = values[np.isfinite(values)]
        low, high = values.min(), values.max()
        pad = 0.05 * (high - low) if high > low else 0.5
        ax.set_ylim(low - pad, high + pad)


def sync_check_line(check):
    """One line with the sync check (overview page and comparison page of the PDF)."""
    if check and np.isfinite(check["correlation"]) and np.isfinite(check["lag"]):
        return f"Sync check: correlation {check['correlation']:.2f}, best shift {check['lag']:+.2f} s"
    return "Sync check: could not be computed (too little common data)"


# =============================================================================
# PDF report
# =============================================================================
def _overview_page(measurement, result, markers, info):
    """Page 1: title, files, event times, sync check, warnings, key figures table, marker list.

    result: StartAnalysis of the measurement; info: see write_report. Returns the Figure.
    """
    fig = Figure(figsize=A4_LANDSCAPE)
    fig.text(0.05, 0.94, f"Luge start measurement: {info.get('name', '')}",
             fontsize=18, weight="bold")
    lines = [
        f"Saved: {info.get('saved_at', '')}",
        # only the file names: full paths are long and depend on the computer
        f"Video file: {Path(info['source_video']).name if info.get('source_video') else '–'}",
        f"IMU file: {Path(info['source_imu']).name if info.get('source_imu') else '–'}",
        "",
        f"Maximum extension on the video clock: {measurement.t_video_event:.3f} s",
        f"Maximum extension on the IMU clock: {measurement.t_imu_event:.3f} s",
    ]
    # sync check computed again, the same way as in the GUI (check_measurement)
    check = check_measurement(measurement)
    lines.append(sync_check_line(check))
    if check["warning"]:
        lines.append(f"Sync check warning: {check['warning']}")
    for warning in info.get("sync_warnings", []):
        if not warning.startswith(SYNC_CHECK_WARNING_STARTS):
            lines.append(f"Warning: {warning}")
    # long lines (paths, warnings) are shortened so they fit on the page
    lines = [textwrap.shorten(line, 150, placeholder=" ...") for line in lines]
    fig.text(0.05, 0.88, "\n".join(lines), fontsize=9, va="top", family="monospace")

    # key figures as a table, one grey title row per group
    ax = fig.add_axes([0.05, 0.10, 0.6, 0.58])    # [left, bottom, width, height] of the page
    ax.axis("off")
    ax.set_title("Key figures", loc="left", fontsize=12, weight="bold")
    cells, group_rows = [], []
    for title, rows in key_figure_groups(result):
        group_rows.append(len(cells) + 1)          # +1: the header row of the table
        cells.append([textwrap.shorten(title, 75, placeholder=" ..."), "", "", ""])
        cells += [[textwrap.shorten(q, 75, placeholder=" ..."), format_value(v, u, q), u, s]
                  for q, v, u, s in rows]
    table = ax.table(cellText=cells, colLabels=["Quantity", "Value", "Unit", "Source"],
                     colWidths=[0.56, 0.26, 0.09, 0.09], loc="upper left", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.15)
    for row in group_rows:
        for col in range(4):
            cell = table[row, col]
            cell.set_facecolor("#e6e6e6")
            cell.get_text().set_weight("bold")
            if cells[row - 1][0].startswith("WARNING"):
                cell.get_text().set_color("#b00000")

    # markers
    ax = fig.add_axes([0.70, 0.12, 0.26, 0.45])
    ax.axis("off")
    ax.set_title("Markers", loc="left", fontsize=12, weight="bold")
    shift = plot_time_shift(measurement)       # same times as in the GUI marker list
    text = "\n".join(f"{m['t_sync'] - shift:.2f} s   {m['label']}" for m in markers) or "no markers"
    ax.text(0, 1, text, va="top", fontsize=9, family="monospace", transform=ax.transAxes)

    note = ("t = 0: maximum extension (rearmost point). x = 0: start position of the sled. "
            "Velocity (IMU) = forward "
            "velocity of event_detection/imu.py (forward_velocity, drift removed), shown from t = -1 s to 4 s; it is "
            "not set to 0 at t = 0. Acceleration phase = t = 0 until a_x is below 0 again (end of the pull "
            "as the sled feels it; the hands are not measured). '–' = no data, e.g. marker not "
            "visible at that moment.")
    fig.text(0.05, 0.015, textwrap.fill(note, 170), fontsize=8, color="gray")
    return fig


def _frames_page(measurement, markers, video_path):
    """Page 4: video frames at t₀ and at the markers (at most MAX_FRAMES pictures).

    Returns the Figure, or None if there is no video file or it cannot be opened.
    """
    if video_path is None:
        return None
    moments = [(0.0, "t₀ max extension")] + [(m["t_sync"], m["label"]) for m in markers]
    shift = plot_time_shift(measurement)       # titles in the time of the GUI plots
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
                ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))       # OpenCV BGR -> RGB
            ax.set_title(f"t = {t_sync - shift:.2f} s   {label}", fontsize=10)
        for ax in axes:
            ax.axis("off")                       # also hides the unused empty axes
    finally:
        capture.release()
    return fig


def _comparison_page(comparison):
    """Last page: two runs compared, exactly as shown in the Comparison tab (no new computation).

    comparison  dictionary from ComparisonTab.comparison_for_report:
        "created"  date and time of the comparison (text)
        "names"    {"A" / "B": name in the run lists}
        "results"  {"A" / "B": StartAnalysis}
        "checks"   {"A" / "B": sync check or None}
        "rows"     [(group title, [(quantity, text A, text B, text difference, main row?), ...]), ...]
        "note"     text below the table
    Returns the Figure.
    """
    names, rows = comparison["names"], comparison["rows"]
    fig = Figure(figsize=A4_LANDSCAPE)
    fig.text(0.05, 0.94, "Comparison", fontsize=18, weight="bold")
    # one line per run: name in its colour, then its sync check (same wording as page 1)
    for i, key in enumerate(("A", "B")):
        y = 0.895 - i * 0.035
        fig.text(0.05, y, f"{key}: {names[key]}", fontsize=11, weight="bold",
                 color=RUN_COLOURS[key])
        fig.text(0.55, y, sync_check_line(comparison["checks"][key]), fontsize=9,
                 family="monospace")
    fig.text(0.05, 0.80, f"Compared: {comparison['created']}", fontsize=9, family="monospace")

    # overlay plot (same drawing as in the Comparison tab), A solid / B dashed
    # [left, bottom, width, height]; the space right of ax_vel is for the legend
    # both plots equally wide and high (the same time range -> the same scale)
    ax_acc = fig.add_axes([0.07, 0.48, 0.31, 0.28])
    ax_vel = fig.add_axes([0.45, 0.48, 0.31, 0.28])
    draw_comparison(ax_acc, ax_vel, {key: (names[key], comparison["results"][key])
                                     for key in ("A", "B")}, fontsize=10)
    for ax in (ax_acc, ax_vel):
        ax.set_xlabel("synchronized time [s]", fontsize=10)
    ax_acc.set_title("Forward acceleration  (t₀ = 0: maximum extension)", fontsize=11)
    ax_vel.set_title("Velocity (IMU)", fontsize=11)

    # comparison table, one grey title row per group, the main row highlighted
    ax = fig.add_axes([0.05, 0.07, 0.90, 0.33])
    ax.axis("off")
    cells, group_rows, main_rows = [], [], []
    for title, group in rows:
        group_rows.append(len(cells) + 1)          # +1: the header row of the table
        cells.append([title, "", "", ""])
        for quantity, a, b, difference, main in group:
            if main:
                main_rows.append(len(cells) + 1)
            cells.append([textwrap.shorten(quantity, 80, placeholder=" ..."), a, b, difference])
    table = ax.table(cellText=cells, colLabels=["Quantity", "Run A", "Run B", "Difference (B − A)"],
                     colWidths=[0.52, 0.16, 0.16, 0.16], loc="upper left", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.15)
    for row, colour in [(r, "#e6e6e6") for r in group_rows] + [(r, "#fff2b3") for r in main_rows]:
        for col in range(4):
            table[row, col].set_facecolor(colour)
            table[row, col].get_text().set_weight("bold")
    fig.text(0.05, 0.025, comparison["note"], fontsize=9, color="gray")
    return fig


def write_report(pdf_path, measurement, markers=(), info=None, video_path=None, comparison=None):
    """Write the PDF report of a SynchronizedMeasurement to pdf_path.

    markers     list of {"t_sync", "label"}
    info        dictionary with name, date, source files, warnings, plot_view (see storage.py)
    video_path  video file for page 4 (None = page 4 is left out)
    comparison  data of the Comparison tab for an extra last page (None = no such page),
                see _comparison_page
    Returns pdf_path.
    """
    info = info or {}
    result = analyze_start(measurement)

    # page 1: overview
    pages = [_overview_page(measurement, result, markers, info)]

    # page 2: signals like in the Measurement tab
    fig = Figure(figsize=A4_LANDSCAPE, layout="constrained")
    draw_signals(fig, measurement, markers, view=info.get("plot_view"))
    pages.append(fig)

    # page 3: analysis plots like in the Analysis tab
    fig = Figure(figsize=A4_LANDSCAPE, layout="constrained")
    axes = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1]})
    draw_analysis(*axes, result, markers)
    pages.append(fig)

    # page 4: video frames (only if there is a video)
    frames = _frames_page(measurement, markers, video_path)
    if frames is not None:
        pages.append(frames)

    # last page: the comparison with another run (only if the Comparison tab showed a valid one)
    if comparison is not None:
        pages.append(_comparison_page(comparison))

    with PdfPages(pdf_path) as pdf:
        for page in pages:
            pdf.savefig(page)
    return pdf_path
