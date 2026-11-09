"""
gui.py
======

Tkinter GUI for the luge start measurement.

The structure follows the lecture notebook "02_Tkinter_GUI.ipynb":
    Step 1/2   tk.Tk() root window, labels
    Step 3     buttons with callbacks
    Step 4     StringVar for status text
    Step 5     matplotlib Figure embedded with FigureCanvasTkAgg
    Step 6     ttk.Notebook with tabs (Measurement / Signals & events / Results)
    Step 7     file dialogs + saving (export of the synchronized data)
    + checkbox, slider, combobox and menu bar from the last notebook cells

Tabs
----
Measurement       -> video frame with marker overlay + SYNCHRONIZED signals
                     (marker x/y, a_x..a_z, w_x..w_z) on one common time axis.
                     A frame slider moves a cursor through all plots.
                     A second slider allows a manual fine correction of the offset.
Signals & events  -> both signals on their OWN clocks with the detected events
                     (useful to check that the event detection works).
Results           -> text summary (events, offsets, detection rate, ...).
"""

from __future__ import annotations

import base64
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np

# Matplotlib must use the Tk backend so that the figure can live inside the
# Tkinter window (see notebook step 5).
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from . import config  # noqa: E402
from .demo_data import generate_demo_data  # noqa: E402
from .imu_processing import (ACC_KEYS, GYR_KEYS, ImuData, forward_acceleration,  # noqa: E402
                             forward_velocity, guess_column_mapping, load_imu_csv,
                             read_csv_table)
from .synchronization import (SyncResult, build_synchronized_table,  # noqa: E402
                              summary_text, synchronize)
from .video_tracking import VideoFrameReader, VideoTrack, draw_overlay, track_video  # noqa: E402

NONE_OPTION = "<not available>"
PREVIEW_WIDTH = 460          # width of the video preview in pixels
COLORS = {"ax": "tab:red", "ay": "tab:green", "az": "tab:blue",
          "gx": "tab:red", "gy": "tab:green", "gz": "tab:blue"}


# =============================================================================
# Dialog to select the IMU columns by hand
# =============================================================================
class ColumnMappingDialog(tk.Toplevel):
    """
    Modal dialog with one combobox per signal. It is pre-filled with the
    automatically detected columns, so in most cases the user only has to
    press OK. ``self.result`` is the mapping dict or None if cancelled.
    """

    LABELS = {"time": "Time", "ax": "Acceleration x", "ay": "Acceleration y",
              "az": "Acceleration z", "gx": "Angular velocity x",
              "gy": "Angular velocity y", "gz": "Angular velocity z"}

    def __init__(self, parent, path: str, columns, guess):
        super().__init__(parent)
        self.title("IMU column mapping")
        self.transient(parent)          # dialog stays on top of the main window
        self.result = None
        self.resizable(False, False)

        tk.Label(self, justify="left",
                 text=f"File: {os.path.basename(path)}\n"
                      "Please check which CSV column contains which signal.").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(10, 6))

        options = [NONE_OPTION] + list(columns)
        self.vars = {}
        for row, (key, label) in enumerate(self.LABELS.items(), start=1):
            tk.Label(self, text=label).grid(row=row, column=0, sticky="w", padx=10, pady=2)
            var = tk.StringVar(value=guess.get(key) or NONE_OPTION)
            # Combobox in readonly mode = only the given choices (notebook cell "combobox")
            ttk.Combobox(self, textvariable=var, values=options, state="readonly",
                         width=40).grid(row=row, column=1, padx=10, pady=2)
            self.vars[key] = var

        tk.Label(self, fg="gray", justify="left",
                 text="Units are detected from the column name:\n"
                      "(ms) -> s,  (g) -> m/s²,  (deg/s) -> rad/s").grid(
            row=len(self.LABELS) + 1, column=0, columnspan=2, sticky="w", padx=10, pady=6)

        buttons = tk.Frame(self)
        buttons.grid(row=len(self.LABELS) + 2, column=0, columnspan=2, pady=(0, 10))
        tk.Button(buttons, text="OK", width=10, command=self._ok).pack(side="left", padx=5)
        tk.Button(buttons, text="Cancel", width=10, command=self.destroy).pack(side="left", padx=5)

        self.grab_set()                  # block the main window while open
        parent.wait_window(self)         # wait until the dialog is closed

    def _ok(self):
        mapping = {k: (None if v.get() == NONE_OPTION else v.get()) for k, v in self.vars.items()}
        if mapping["time"] is None:
            messagebox.showwarning("Missing column", "Please select the time column.", parent=self)
            return
        self.result = mapping
        self.destroy()


# =============================================================================
# Main application
# =============================================================================
class LugeStartApp:
    """The main window of the luge start analysis."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Luge Start Analysis - Video + IMU synchronisation")
        # Window size: 1450x880 or smaller if the screen is smaller
        width = min(1450, self.root.winfo_screenwidth() - 40)
        height = min(880, self.root.winfo_screenheight() - 80)
        self.root.geometry(f"{width}x{height}+10+10")

        # --- data -------------------------------------------------------------
        self.track: Optional[VideoTrack] = None
        self.imu: Optional[ImuData] = None
        self.sync: Optional[SyncResult] = None
        self.frame_reader: Optional[VideoFrameReader] = None
        self._photo = None            # reference to the shown image (must be kept!)
        self._busy = False

        # --- Tkinter variables (they update the widgets automatically) --------
        self.status = tk.StringVar(value="Open a video and an IMU CSV file (or load the demo data).")
        self.forward_axis = tk.StringVar(value=config.IMU_FORWARD_AXIS)
        self.invert_axis = tk.BooleanVar(value=config.IMU_FORWARD_SIGN < 0)
        self.use_xcorr = tk.BooleanVar(value=False)
        self.show_video_acc = tk.BooleanVar(value=True)
        self.manual_ms = tk.IntVar(value=0)
        self.frame_index = tk.IntVar(value=0)
        self.frame_info = tk.StringVar(value="No video loaded")

        self._build_menu()
        self._build_toolbar()
        self._build_tabs()
        self._build_status_bar()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------------
    # GUI construction
    # ------------------------------------------------------------------------
    def _build_menu(self):
        """Menu bar (notebook cell "menu bar")."""
        menu_bar = tk.Menu(self.root)
        file_menu = tk.Menu(menu_bar, tearoff=0)
        file_menu.add_command(label="Open video...", command=self.open_video)
        file_menu.add_command(label="Open IMU CSV...", command=self.open_imu)
        file_menu.add_command(label="Generate + load demo data", command=self.load_demo)
        file_menu.add_separator()
        file_menu.add_command(label="Export synchronized CSV...", command=self.export_csv)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_close)
        menu_bar.add_cascade(label="File", menu=file_menu)
        self.root.config(menu=menu_bar)

    def _build_toolbar(self):
        """Row of buttons and settings at the top of the window."""
        bar = tk.Frame(self.root)
        bar.pack(fill="x", padx=10, pady=(8, 0))

        self.buttons = [
            tk.Button(bar, text="Open video", command=self.open_video),
            tk.Button(bar, text="Open IMU CSV", command=self.open_imu),
            tk.Button(bar, text="Demo data", command=self.load_demo),
            tk.Button(bar, text="Export CSV", command=self.export_csv),
        ]
        for b in self.buttons:
            b.pack(side="left", padx=(0, 6))

        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=10)

        # Which IMU axis points forward (combobox) + invert (checkbox)
        tk.Label(bar, text="IMU forward axis:").pack(side="left")
        axis_box = ttk.Combobox(bar, textvariable=self.forward_axis, values=ACC_KEYS,
                                state="readonly", width=4)
        axis_box.pack(side="left", padx=(4, 4))
        axis_box.bind("<<ComboboxSelected>>", lambda e: self._run_sync())
        tk.Checkbutton(bar, text="invert", variable=self.invert_axis,
                       command=self._run_sync).pack(side="left")
        tk.Checkbutton(bar, text="refine offset with cross-correlation",
                       variable=self.use_xcorr, command=self._run_sync).pack(side="left", padx=(10, 0))

        self.progress = ttk.Progressbar(bar, length=200, mode="determinate")
        self.progress.pack(side="right")

    def _build_tabs(self):
        """Notebook with three tabs (notebook step 6)."""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=8)

        self.tab_measure = ttk.Frame(self.notebook)
        self.tab_events = ttk.Frame(self.notebook)
        self.tab_results = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_measure, text="Measurement")
        self.notebook.add(self.tab_events, text="Signals & events")
        self.notebook.add(self.tab_results, text="Results")

        self._build_measurement_tab()
        self._build_events_tab()
        self._build_results_tab()
        # Event that fires whenever the user switches the tab
        self.notebook.bind("<<NotebookTabChanged>>",
                           lambda e: self.root.after_idle(self._fit_figures))

    def _fit_figures(self):
        """
        Make each figure exactly as big as its canvas widget.

        Workaround for a matplotlib/Tk quirk on Windows with display scaling
        (e.g. 150 %): a figure that is drawn for the first time while its tab
        is hidden gets the wrong size when the tab becomes visible.
        """
        for canvas, fig in ((self.canvas_measure, self.fig_measure),
                            (self.canvas_events, self.fig_events)):
            widget = canvas.get_tk_widget()
            w, h = widget.winfo_width(), widget.winfo_height()
            if w > 1 and h > 1:
                fig.set_size_inches(w / fig.dpi, h / fig.dpi, forward=False)
                canvas.draw_idle()

    def _build_measurement_tab(self):
        tab = self.tab_measure
        tab.columnconfigure(1, weight=1)
        tab.rowconfigure(0, weight=1)

        # ---------------- left: video preview + frame slider ----------------
        left = tk.Frame(tab)
        left.grid(row=0, column=0, sticky="ns", padx=(0, 8))
        # A label shows the video frame as an image. Without an image Tkinter
        # would interpret width/height as CHARACTERS, so we start with an empty
        # placeholder image of the right size in pixels.
        self._blank = tk.PhotoImage(width=PREVIEW_WIDTH, height=260)
        self.video_label = tk.Label(left, image=self._blank, text="(video preview)",
                                    compound="center", bg="black", fg="white")
        self.video_label.pack()
        tk.Label(left, textvariable=self.frame_info, anchor="w", justify="left",
                 font=("Consolas", 10)).pack(fill="x", pady=(6, 0))
        tk.Label(left, text="Frame").pack(anchor="w", pady=(8, 0))
        # Slider (notebook cell "slider") to step through the video
        self.frame_slider = tk.Scale(left, from_=0, to=0, orient=tk.HORIZONTAL,
                                     variable=self.frame_index, command=self._on_frame_change,
                                     length=PREVIEW_WIDTH)
        self.frame_slider.pack(fill="x")
        nav = tk.Frame(left)
        nav.pack(fill="x")
        tk.Button(nav, text="<", width=3, command=lambda: self._step_frame(-1)).pack(side="left")
        tk.Button(nav, text=">", width=3, command=lambda: self._step_frame(+1)).pack(side="left", padx=4)
        tk.Button(nav, text="Go to max extension",
                  command=self._goto_event).pack(side="left", padx=4)

        # Manual offset correction
        box = tk.LabelFrame(left, text="Synchronisation", padx=6, pady=6)
        box.pack(fill="x", pady=(14, 0))
        tk.Label(box, text="Manual fine correction of the offset [ms]").pack(anchor="w")
        tk.Scale(box, from_=-300, to=300, orient=tk.HORIZONTAL, variable=self.manual_ms,
                 command=self._on_manual_change, length=PREVIEW_WIDTH - 20).pack(fill="x")
        tk.Button(box, text="Reset correction", command=lambda: self._on_manual_change(0, reset=True)
                  ).pack(anchor="w")
        tk.Checkbutton(box, text="Show acceleration from video (black dashed)",
                       variable=self.show_video_acc,
                       command=self._draw_measurement).pack(anchor="w", pady=(6, 0))
        self.offset_label = tk.Label(box, text="Offset: -", font=("Consolas", 10), justify="left")
        self.offset_label.pack(anchor="w", pady=(6, 0))

        # ---------------- right: synchronized plots --------------------------
        right = tk.Frame(tab)
        right.grid(row=0, column=1, sticky="nsew")
        self.fig_measure = Figure(figsize=(6, 4), dpi=100, layout="constrained")
        self.axes_measure = self.fig_measure.subplots(3, 1, sharex=True)
        self.canvas_measure = FigureCanvasTkAgg(self.fig_measure, master=right)
        # Matplotlib toolbar: zoom / pan / save the figure
        NavigationToolbar2Tk(self.canvas_measure, right).update()
        self.canvas_measure.get_tk_widget().pack(fill="both", expand=True)
        self._draw_measurement()

    def _build_events_tab(self):
        self.fig_events = Figure(figsize=(6, 4), dpi=100, layout="constrained")
        self.axes_events = self.fig_events.subplots(2, 1)
        self.canvas_events = FigureCanvasTkAgg(self.fig_events, master=self.tab_events)
        NavigationToolbar2Tk(self.canvas_events, self.tab_events).update()
        self.canvas_events.get_tk_widget().pack(fill="both", expand=True)
        self._draw_events()

    def _build_results_tab(self):
        self.results_text = tk.Text(self.tab_results, font=("Consolas", 11), wrap="none")
        self.results_text.pack(fill="both", expand=True, padx=6, pady=6)
        self._show_results()

    def _build_status_bar(self):
        """Status line at the bottom (notebook step 4)."""
        tk.Label(self.root, textvariable=self.status, bg="lightgray", relief="sunken",
                 anchor="w", padx=8, pady=4).pack(fill="x", side="bottom")

    # ------------------------------------------------------------------------
    # Actions (callbacks of buttons and menu)
    # ------------------------------------------------------------------------
    def _set_busy(self, busy: bool):
        """Disable the buttons while a long task (tracking) is running."""
        self._busy = busy
        for b in self.buttons:
            b.config(state="disabled" if busy else "normal")
        self.root.config(cursor="watch" if busy else "")
        self.root.update_idletasks()

    def _progress(self, current: int, total: int):
        """Progress callback for the tracking (keeps the window responsive)."""
        self.progress["maximum"] = max(total, 1)
        self.progress["value"] = current
        self.status.set(f"Tracking marker ... frame {current} / {total}")
        self.root.update()

    def open_video(self, path: Optional[str] = None):
        if self._busy:
            return
        if path is None:
            path = filedialog.askopenfilename(
                title="Open video", filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.MP4 *.MOV"),
                                               ("All files", "*.*")])
            if not path:
                return
        self._set_busy(True)
        try:
            track = track_video(path, progress_callback=self._progress)
        except Exception as exc:
            messagebox.showerror("Video tracking failed", str(exc))
            self.status.set("Video tracking failed.")
            return
        finally:
            self._set_busy(False)

        self.track = track
        if self.frame_reader is not None:
            self.frame_reader.release()
        self.frame_reader = VideoFrameReader(path)
        self.frame_slider.config(to=track.n_frames - 1)
        self.status.set(f"Video tracked: {os.path.basename(path)}  "
                        f"(marker found in {100 * track.detection_rate:.1f} % of the frames)")
        self._run_sync()

    def open_imu(self, path: Optional[str] = None, ask_mapping: bool = True):
        if self._busy:
            return
        if path is None:
            path = filedialog.askopenfilename(
                title="Open IMU CSV", filetypes=[("CSV files", "*.csv *.txt"), ("All files", "*.*")])
            if not path:
                return
        try:
            mapping = None
            if ask_mapping:
                columns = list(read_csv_table(path).columns)
                dialog = ColumnMappingDialog(self.root, path, columns, guess_column_mapping(columns))
                if dialog.result is None:
                    return
                mapping = dialog.result
            imu = load_imu_csv(path, mapping)
        except Exception as exc:
            messagebox.showerror("Loading IMU data failed", str(exc))
            return

        self.imu = imu
        msg = f"IMU loaded: {os.path.basename(path)}  ({imu.fs:.0f} Hz, {imu.t[-1]:.1f} s)"
        if imu.warnings:
            msg += "  - warnings, see Results tab"
        self.status.set(msg)
        self._run_sync()

    def load_demo(self):
        """Generate the synthetic demo data and load it."""
        if self._busy:
            return
        out_dir = os.path.join(os.getcwd(), "demo_data")
        self._set_busy(True)
        self.status.set("Generating demo data ...")
        self.root.update()
        try:
            paths = generate_demo_data(out_dir)
        except Exception as exc:
            messagebox.showerror("Demo data", str(exc))
            return
        finally:
            self._set_busy(False)
        self.load_files(paths["video"], paths["imu"])

    def load_files(self, video_path: Optional[str], imu_path: Optional[str]):
        """Load files given on the command line (without dialogs)."""
        if imu_path:
            self.open_imu(imu_path, ask_mapping=False)
        if video_path:
            self.open_video(video_path)

    def export_csv(self):
        """Save the synchronized signals (notebook step 7: saving)."""
        if self.sync is None:
            messagebox.showwarning("Nothing to export", "Load a video and an IMU file first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            initialfile="synchronized_measurement.csv",
                                            filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        table = build_synchronized_table(self.track, self.imu, self.sync)
        table.to_csv(path, index=False, float_format="%.6f")
        summary_path = os.path.splitext(path)[0] + "_summary.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(summary_text(self.track, self.imu, self.sync))
        messagebox.showinfo("Saved", f"Saved to:\n{path}\n{summary_path}")
        self.status.set(f"Exported: {path}")

    # ------------------------------------------------------------------------
    # Synchronisation and callbacks of the controls
    # ------------------------------------------------------------------------
    def _run_sync(self):
        """(Re-)compute events + offset with the current settings and redraw."""
        self.sync = None
        if self.track is not None and self.imu is not None:
            try:
                self.sync = synchronize(
                    self.track, self.imu,
                    axis=self.forward_axis.get(),
                    sign=-1 if self.invert_axis.get() else 1,
                    use_xcorr=self.use_xcorr.get(),
                    manual_correction=self.manual_ms.get() / 1000.0)
            except Exception as exc:
                messagebox.showerror("Synchronisation failed", str(exc))
        self._redraw_all()
        if self.sync is not None:
            self._goto_event()

    def _on_manual_change(self, value, reset: bool = False):
        if reset:
            self.manual_ms.set(0)
        if self.sync is not None:
            self.sync.manual_correction = self.manual_ms.get() / 1000.0
            self._draw_measurement()
            self._show_results()
            self._update_offset_label()

    def _on_frame_change(self, _value=None):
        self._show_frame()
        self._update_cursor()

    def _step_frame(self, step: int):
        if self.track is None:
            return
        new = int(np.clip(self.frame_index.get() + step, 0, self.track.n_frames - 1))
        self.frame_index.set(new)
        self._on_frame_change()

    def _goto_event(self):
        if self.sync is not None:
            self.frame_index.set(self.sync.video_event.frame_index)
            self._on_frame_change()

    # ------------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------------
    def _redraw_all(self):
        self._draw_measurement()
        self._draw_events()
        self._show_results()
        self._update_offset_label()
        self._on_frame_change()

    def _video_times(self):
        """Video time axis: synchronized if possible, else the own clock."""
        if self.sync is not None:
            return self.sync.video_to_sync(self.track.t)
        return self.track.t

    def _imu_times(self):
        if self.sync is not None:
            return self.sync.imu_to_sync(self.imu.t)
        return self.imu.t

    def _draw_measurement(self):
        """The 3 synchronized plots of the Measurement tab."""
        ax_pos, ax_acc, ax_gyr = self.axes_measure
        for ax in self.axes_measure:
            ax.clear()
            ax.grid(True, alpha=0.3)

        if self.track is not None:
            tv = self._video_times()
            ax_pos.plot(tv, self.track.x_m, color="tab:purple", label="x (forward)")
            ax_pos.plot(tv, self.track.y_m, color="tab:orange", label="y (up)")
        if self.imu is not None:
            ti = self._imu_times()
            for key in ACC_KEYS:
                if self.imu.available(key):
                    ax_acc.plot(ti, self.imu.filtered[key], color=COLORS[key], lw=1,
                                label=config.SIGNAL_LABELS[key])
            for key in GYR_KEYS:
                if self.imu.available(key):
                    ax_gyr.plot(ti, self.imu.filtered[key], color=COLORS[key], lw=1,
                                label=config.SIGNAL_LABELS[key])
        if self.track is not None and self.show_video_acc.get():
            # Video acceleration in forward direction. Plotted with the sign of
            # the selected IMU axis so that it can be compared directly.
            sign = -1 if self.invert_axis.get() else 1
            ax_acc.plot(self._video_times(), sign * self.track.ax, "k--", lw=1.2,
                        label="a_forward (video)")

        ax_pos.set_ylabel("marker position [m]")
        ax_acc.set_ylabel("acceleration [m/s²]")
        ax_gyr.set_ylabel("angular velocity [rad/s]")
        if self.sync is not None:
            ax_pos.set_title("Synchronized signals  (t = 0: maximum extension)")
            ax_gyr.set_xlabel("synchronized time t [s]")
            for ax in self.axes_measure:
                ax.axvline(0.0, color="red", ls="--", lw=1.2, label="max extension")
            # Show the time range of the video (+ margin) by default
            tv = self._video_times()
            ax_gyr.set_xlim(tv[0] - 0.5, tv[-1] + 0.5)
        else:
            ax_pos.set_title("Signals NOT synchronized (each on its own clock)")
            ax_gyr.set_xlabel("time [s]")

        for ax in self.axes_measure:
            if ax.lines:
                ax.legend(loc="upper left", fontsize=8, ncol=4)

        # Cursor lines (moved by the frame slider)
        self.cursor_lines = [ax.axvline(np.nan, color="gray", lw=1) for ax in self.axes_measure]
        self._update_cursor(draw=False)
        # layout="constrained" re-arranges the subplots automatically
        self.canvas_measure.draw_idle()

    def _update_cursor(self, draw: bool = True):
        if self.track is None or not hasattr(self, "cursor_lines"):
            return
        i = self.frame_index.get()
        t = self._video_times()[min(i, self.track.n_frames - 1)]
        for line in self.cursor_lines:
            line.set_xdata([t, t])
        if draw:
            self.canvas_measure.draw_idle()

    def _draw_events(self):
        """Signals on their own clocks + detected events (for checking)."""
        ax_v, ax_i = self.axes_events
        for ax in self.axes_events:
            ax.clear()
            ax.grid(True, alpha=0.3)

        if self.track is not None:
            ax_v.plot(self.track.t, self.track.x_m, color="tab:purple", label="x (forward) [m]")
            ax_v.plot(self.track.t, self.track.vx, color="tab:gray", lw=1,
                      label="v (forward) [m/s]")
            ax_v.axhline(0, color="black", lw=0.6)
        ax_v.set_title("Video (video clock)")
        ax_v.set_xlabel("t_video [s]")
        ax_v.set_ylabel("position [m] / velocity [m/s]")

        if self.imu is not None:
            axis = self.forward_axis.get()
            sign = -1 if self.invert_axis.get() else 1
            try:
                a = forward_acceleration(self.imu, axis, sign)
                v = forward_velocity(self.imu, axis, sign)
                ax_i.plot(self.imu.t, a, color="tab:red", lw=1, label=f"a_forward ({axis}) [m/s²]")
                ax_i.plot(self.imu.t, 5 * v, color="tab:gray", lw=1,
                          label="5 × v_forward (integrated) [m/s]")
            except ValueError:
                pass
        ax_i.set_title("IMU (IMU clock)")
        ax_i.set_xlabel("t_imu [s]")
        ax_i.set_ylabel("acceleration [m/s²]")

        if self.sync is not None:
            ve, ie = self.sync.video_event, self.sync.imu_event
            ax_v.axvline(ve.t, color="red", ls="--", label=f"max extension t = {ve.t:.3f} s")
            ax_v.plot(ve.t, ve.x_m, "ro")
            ax_i.axvline(ie.t, color="red", ls="--",
                         label=f"max extension t = {ie.t:.3f} s ({ie.method})")
            ax_i.axvline(ie.t_peak, color="orange", ls=":", label=f"pull peak t = {ie.t_peak:.3f} s")
            ax_i.axhline(0, color="black", lw=0.6)

        for ax in self.axes_events:
            if ax.lines:
                ax.legend(loc="upper left", fontsize=8)
        # layout="constrained" re-arranges the subplots automatically
        self.canvas_events.draw_idle()

    def _show_results(self):
        self.results_text.config(state="normal")
        self.results_text.delete("1.0", tk.END)
        if self.sync is not None:
            text = summary_text(self.track, self.imu, self.sync)
        else:
            text = ("No synchronized result yet.\n\n"
                    f"Video loaded: {'yes' if self.track is not None else 'no'}\n"
                    f"IMU loaded:   {'yes' if self.imu is not None else 'no'}")
            if self.imu is not None and self.imu.warnings:
                text += "\n\nIMU warnings:\n" + "\n".join(f"  - {w}" for w in self.imu.warnings)
        self.results_text.insert("1.0", text)
        self.results_text.config(state="disabled")   # read only

    def _update_offset_label(self):
        if self.sync is None:
            self.offset_label.config(text="Offset: -")
            return
        s = self.sync
        xc = f"{s.offset_xcorr:+.4f} s" if s.offset_xcorr is not None else "n/a"
        self.offset_label.config(text=f"event based : {s.offset_event:+.4f} s\n"
                                      f"cross-corr. : {xc}\n"
                                      f"USED        : {s.offset:+.4f} s")

    def _show_frame(self):
        """Show the current video frame with marker overlay in the preview."""
        if self.track is None or self.frame_reader is None:
            return
        i = self.frame_index.get()
        frame = self.frame_reader.get(i)
        if frame is None:
            return
        t_video = self.track.t[i]
        frame = draw_overlay(frame, self.track, i)

        # Scale the frame to the preview width
        scale = PREVIEW_WIDTH / frame.shape[1]
        frame = cv2.resize(frame, (PREVIEW_WIDTH, int(frame.shape[0] * scale)))
        # Tkinter can display PNG images directly -> encode the frame as PNG.
        # (this avoids an extra dependency like Pillow)
        ok, buf = cv2.imencode(".png", frame)
        if ok:
            self._photo = tk.PhotoImage(data=base64.b64encode(buf.tobytes()).decode("ascii"))
            self.video_label.config(image=self._photo, text="")

        info = f"frame {i:5d}   t_video = {t_video:7.3f} s"
        if self.sync is not None:
            info += f"\n             t_sync  = {self.sync.video_to_sync(t_video):+7.3f} s"
        x = self.track.x_m[i]
        info += f"\n             x = {x * 100:6.1f} cm" if not np.isnan(x) else "\n             x = (no marker)"
        self.frame_info.set(info)

    def _on_close(self):
        if self.frame_reader is not None:
            self.frame_reader.release()
        self.root.destroy()


def run_app(video_path: Optional[str] = None, imu_path: Optional[str] = None,
            demo: bool = False, axis: str = config.IMU_FORWARD_AXIS,
            invert: bool = False, xcorr: bool = False) -> None:
    """Create the window, optionally load files, and start the Tk main loop."""
    root = tk.Tk()
    app = LugeStartApp(root)
    # Settings from the command line -> GUI controls
    app.forward_axis.set(axis)
    app.invert_axis.set(invert)
    app.use_xcorr.set(xcorr)
    if demo:
        root.after(100, app.load_demo)
    elif video_path or imu_path:
        root.after(100, lambda: app.load_files(video_path, imu_path))
    # mainloop() keeps the window open and reacts to user events (notebook step 1)
    root.mainloop()
