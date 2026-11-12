"""
gui.py                            Owner: Pia
======

Requirement: "GUI for the measurement with a measurement tab that shows the
synchronized signals".

Built with the building blocks from lecture notebook "02_Tkinter_GUI.ipynb":
    - tk.Tk() main window                         (step 1)
    - Buttons with callback functions             (step 3)
    - StringVar / BooleanVar                      (step 4)
    - Matplotlib figure inside Tkinter            (step 5)
    - ttk.Notebook with a "Measurement" tab       (step 6)
    - filedialog to choose the files              (step 7)

The GUI only works with the data types from models.py
(ImuData, VideoTrack, SynchronizedMeasurement). All calls into the other
modules are collected in the section "Data sources" below - that is the only
place that has to change when the real modules are connected.

Structure (one class per tab and per plot, so that more can be added later):
    LugeStartApp      main window: buttons, tabs, status line, loaded data
    MeasurementTab    the "Measurement" tab with three plots
    SignalPlot        one plot + one checkbox per signal

Window layout:
    [Open video] [Open IMU CSV] [Load demo data]
    +-- Measurement --------------------------------------------+
    |  [x] x [x] y | [x] a_x [x] a_y [x] a_z | [x] w_x ...       |
    |  plot 1: marker position x, y   (camera)                  |
    |  plot 2: accelerations a_x, a_y, a_z   (IMU)              |
    |  plot 3: angular velocities w_x, w_y, w_z   (IMU)         |
    |  all on the synchronized time axis, t = 0 = max extension |
    +-----------------------------------------------------------+
    status line
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

# Matplotlib must use the Tk backend to be shown inside the window
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from . import config
from .demo_data import make_demo_measurement
from .imu_processing import load_imu_csv
from .models import ImuData, SynchronizedMeasurement, VideoTrack
from .synchronization import synchronize
from .video_tracking import track_video


# =============================================================================
# Data sources
# The ONLY place where the GUI calls the other modules. Everything returned
# from here is one of the types in models.py.
# =============================================================================
def load_video(path, progress_callback=None):
    """Video file -> VideoTrack  (uses track_video from Ines)."""
    track = track_video(path, progress_callback=progress_callback)
    t = np.asarray(track["t"], dtype=float)
    # track_video does not return the frame rate; it is 1 / frame interval
    fps = 1.0 / np.median(np.diff(t)) if len(t) > 1 else float("nan")
    return VideoTrack(t=t, x=track["x"], y=track["y"], fps=fps)


def load_imu(path):
    """IMU CSV file -> ImuData  (uses load_imu_csv from Julius)."""
    imu = load_imu_csv(path)
    return ImuData(t=imu["t"],
                   acc=np.column_stack([imu["ax"], imu["ay"], imu["az"]]),
                   gyro=np.column_stack([imu["gx"], imu["gy"], imu["gz"]]))


def synchronize_measurement(video, imu):
    """VideoTrack + ImuData -> SynchronizedMeasurement  (uses synchronize from Ines)."""
    video_dict = {"t": video.t, "x": video.x, "y": video.y}
    imu_dict = {"t": imu.t,
                "ax": imu.acc[:, 0], "ay": imu.acc[:, 1], "az": imu.acc[:, 2],
                "gx": imu.gyro[:, 0], "gy": imu.gyro[:, 1], "gz": imu.gyro[:, 2]}
    t_video_event, t_imu_event, _offset = synchronize(video_dict, imu_dict)
    return SynchronizedMeasurement(video=video, imu=imu,
                                   t_video_event=float(t_video_event),
                                   t_imu_event=float(t_imu_event))


def load_demo_measurement():
    """Synthetic SynchronizedMeasurement (see demo_data.py)."""
    return make_demo_measurement()


# =============================================================================
# One plot with checkboxes
# =============================================================================
class SignalPlot:
    """
    One matplotlib axes that shows several signals over time, plus one
    checkbox per signal to show / hide it.
    """

    EVENT_LABEL = "max extension (t = 0)"

    def __init__(self, ax, title, ylabel, signal_names, redraw):
        self.ax = ax
        self.title = title                 # also the title of the checkbox group
        self.ylabel = ylabel               # axis label incl. unit
        self.signal_names = signal_names   # e.g. ("a_x", "a_y", "a_z")
        self.redraw = redraw               # function that redraws the canvas
        self.lines = {}                    # signal name -> matplotlib line
        # One BooleanVar per signal: True = visible. Kept when new data is loaded.
        self.visible = {name: tk.BooleanVar(value=True) for name in signal_names}

    def build_checkboxes(self, parent):
        """Create a group of checkboxes inside parent and return it."""
        group = ttk.LabelFrame(parent, text=self.title)
        for name in self.signal_names:
            ttk.Checkbutton(group, text=name, variable=self.visible[name],
                            command=self.on_checkbox).pack(side="left", padx=4)
        return group

    def draw(self, t, signals, synchronized, empty_text):
        """
        Draw the signals.
            t            time axis [s], shape (N,)  (None = no data)
            signals      array of shape (N, number of signals)
            synchronized True -> mark t = 0 (maximum extension)
            empty_text   text shown when there is no data
        """
        ax = self.ax
        ax.clear()
        self.lines = {}
        ax.set_ylabel(self.ylabel)
        ax.grid(True, alpha=0.3)

        if t is None:
            ax.text(0.5, 0.5, empty_text, transform=ax.transAxes,
                    ha="center", va="center", color="gray")
            return

        for i, name in enumerate(self.signal_names):
            (self.lines[name],) = ax.plot(t, signals[:, i], label=name)
        if synchronized:
            ax.axvline(0, color="red", linestyle="--", label=self.EVENT_LABEL)
        self.apply_visibility()

    def apply_visibility(self):
        """Show / hide the lines according to the checkboxes, update legend and y range."""
        for name, line in self.lines.items():
            line.set_visible(self.visible[name].get())

        # Legend only with the visible lines (and the t = 0 marker)
        handles = [h for h in self.ax.get_lines() if h.get_visible()]
        if handles:
            self.ax.legend(handles=handles, loc="upper left", fontsize=8)
        elif self.ax.get_legend() is not None:
            self.ax.get_legend().remove()

        # Fit the y axis to the visible signals only
        self.ax.relim(visible_only=True)
        self.ax.autoscale_view(scalex=False)

    def on_checkbox(self):
        self.apply_visibility()
        self.redraw()


# =============================================================================
# "Measurement" tab
# =============================================================================
class MeasurementTab(ttk.Frame):
    """Three plots on a common time axis: position, acceleration, angular velocity."""

    def __init__(self, parent):
        super().__init__(parent)

        # ---- figure (notebook step 5) ------------------------------------------
        # 3 plots below each other that share the same time axis (sharex)
        self.figure = Figure(figsize=(6, 4), dpi=100, layout="constrained")
        ax_position, ax_acc, ax_gyro = self.figure.subplots(3, 1, sharex=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)

        redraw = self.canvas.draw_idle
        self.position_plot = SignalPlot(ax_position, "Camera", "position [m]",
                                        ("x", "y"), redraw)
        self.acc_plot = SignalPlot(ax_acc, "Acceleration (IMU)", "acceleration [m/s²]",
                                   ("a_x", "a_y", "a_z"), redraw)
        self.gyro_plot = SignalPlot(ax_gyro, "Angular velocity (IMU)",
                                    "angular velocity [rad/s]",
                                    ("ω_x", "ω_y", "ω_z"), redraw)
        self.plots = (self.position_plot, self.acc_plot, self.gyro_plot)

        # ---- checkboxes above the plots ----------------------------------------
        controls = ttk.Frame(self)
        controls.pack(fill="x", pady=(6, 0))
        for plot in self.plots:
            plot.build_checkboxes(controls).pack(side="left", padx=(0, 10))

        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.show(video=None, imu=None, measurement=None)

    def show(self, video, imu, measurement):
        """
        Draw the loaded data.
            measurement  SynchronizedMeasurement -> common time axis, t = 0 marked
            otherwise    the single loaded VideoTrack / ImuData on its own clock
        """
        if measurement is not None:
            video, imu = measurement.video, measurement.imu
            t_video, t_imu = measurement.video_t_sync, measurement.imu_t_sync
            synchronized = True
        else:
            t_video = video.t if video is not None else None
            t_imu = imu.t if imu is not None else None
            synchronized = False

        position = np.column_stack([video.x, video.y]) if video is not None else None
        self.position_plot.draw(t_video, position, synchronized, "No video loaded")
        self.acc_plot.draw(t_imu, imu.acc if imu is not None else None,
                           synchronized, "No IMU data loaded")
        self.gyro_plot.draw(t_imu, imu.gyro if imu is not None else None,
                            synchronized, "No IMU data loaded")

        # ---- title, time axis label and time range ---------------------------
        top_ax, bottom_ax = self.position_plot.ax, self.gyro_plot.ax
        if synchronized:
            top_ax.set_title("Synchronized signals  (t = 0: maximum extension)")
            bottom_ax.set_xlabel("synchronized time [s]")
            # Only the time range in which BOTH devices recorded
            start = max(t_video[0], t_imu[0])
            end = min(t_video[-1], t_imu[-1])
            if start < end:
                bottom_ax.set_xlim(start, end)
        elif video is not None:
            top_ax.set_title("Not synchronized - open the IMU CSV too")
            bottom_ax.set_xlabel("time on the video clock [s]")
            bottom_ax.set_xlim(t_video[0], t_video[-1])
        elif imu is not None:
            top_ax.set_title("Not synchronized - open the video too")
            bottom_ax.set_xlabel("time on the IMU clock [s]")
            bottom_ax.set_xlim(t_imu[0], t_imu[-1])
        else:
            top_ax.set_title("Open a video and an IMU CSV file, or load the demo data")
            bottom_ax.set_xlabel("time [s]")

        self.canvas.draw_idle()


# =============================================================================
# Main window
# =============================================================================
class LugeStartApp:

    def __init__(self, window):
        self.window = window
        self.window.title(config.WINDOW_TITLE)
        self.window.geometry(config.WINDOW_SIZE)

        # The measured data (None as long as nothing is loaded)
        self.video = None          # VideoTrack
        self.imu = None            # ImuData
        self.measurement = None    # SynchronizedMeasurement (needs both)

        # Status text at the bottom of the window (StringVar, notebook step 4)
        self.status = tk.StringVar(value="Open a video and an IMU CSV file.")

        # ---- row of buttons ----------------------------------------------------
        button_row = tk.Frame(window)
        button_row.pack(fill="x", padx=10, pady=10)
        tk.Button(button_row, text="Open video", command=self.open_video).pack(side="left")
        tk.Button(button_row, text="Open IMU CSV", command=self.open_imu).pack(side="left", padx=10)
        tk.Button(button_row, text="Load demo data", command=self.load_demo).pack(side="left")

        # ---- tabs (notebook step 6) --------------------------------------------
        notebook = ttk.Notebook(window)
        notebook.pack(fill="both", expand=True, padx=10)
        self.measurement_tab = MeasurementTab(notebook)
        notebook.add(self.measurement_tab, text="Measurement")

        # ---- status line -------------------------------------------------------
        tk.Label(window, textvariable=self.status, bg="lightgray", anchor="w",
                 relief="sunken", padx=8, pady=4).pack(fill="x", padx=10, pady=10)

    # -------------------------------------------------------------------------
    # Button callbacks
    # -------------------------------------------------------------------------
    def open_video(self, path=None):
        if path is None:
            path = filedialog.askopenfilename(title="Open video",
                                              filetypes=[("Video", "*.mp4 *.avi *.mov"),
                                                         ("All files", "*.*")])
            if not path:          # user pressed "Cancel"
                return
        try:
            self.video = load_video(path, progress_callback=self.show_progress)
        except Exception as error:
            messagebox.showerror("Video error", f"Could not load the video:\n{error}")
            self.status.set("Video could not be loaded.")
            return
        self.status.set(f"Video loaded: {os.path.basename(path)} "
                        f"({len(self.video.t)} frames, {self.video.fps:.0f} fps)")
        self.update_measurement()

    def open_imu(self, path=None):
        if path is None:
            path = filedialog.askopenfilename(title="Open IMU CSV",
                                              filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
            if not path:
                return
        try:
            self.imu = load_imu(path)
        except Exception as error:
            messagebox.showerror("IMU error", f"Could not load the IMU file:\n{error}")
            self.status.set("IMU file could not be loaded.")
            return
        self.status.set(f"IMU loaded: {os.path.basename(path)} ({len(self.imu.t)} samples)")
        self.update_measurement()

    def load_demo(self):
        """Load the synthetic test measurement (see demo_data.py)."""
        try:
            measurement = load_demo_measurement()
        except Exception as error:
            messagebox.showerror("Demo data error", f"Could not create the demo data:\n{error}")
            return
        self.video, self.imu = measurement.video, measurement.imu
        self.measurement = measurement
        self.status.set("Demo data loaded.")
        self.refresh_plots()

    def show_progress(self, frame, n_frames):
        """Called by the video tracking for every frame -> show the progress."""
        if frame % 10 == 0:
            self.status.set(f"Tracking marker ... frame {frame} / {n_frames}")
            self.window.update()   # redraw the window so that the text is visible

    # -------------------------------------------------------------------------
    # Synchronize and plot
    # -------------------------------------------------------------------------
    def update_measurement(self):
        """Synchronize if video AND IMU are loaded, then plot."""
        self.measurement = None
        if self.video is None:
            self.status.set(self.status.get() + "  -  Please also open the video: "
                            "both files are needed for the synchronization.")
        elif self.imu is None:
            self.status.set(self.status.get() + "  -  Please also open the IMU CSV: "
                            "both files are needed for the synchronization.")
        else:
            try:
                self.measurement = synchronize_measurement(self.video, self.imu)
            except Exception as error:
                messagebox.showerror("Synchronization error",
                                     f"Could not synchronize video and IMU:\n{error}")
                self.status.set("Synchronization failed - see the error message.")
                return
        self.refresh_plots()

    def refresh_plots(self):
        """Redraw the measurement tab with the currently loaded data."""
        try:
            self.measurement_tab.show(self.video, self.imu, self.measurement)
        except Exception as error:
            messagebox.showerror("Plot error", f"Could not show the data:\n{error}")
            return
        m = self.measurement
        if m is not None:
            self.status.set(f"Max extension: video t = {m.t_video_event:.3f} s, "
                            f"IMU t = {m.t_imu_event:.3f} s  ->  "
                            f"offset = {m.offset:.3f} s")


def run_app():
    window = tk.Tk()
    LugeStartApp(window)
    window.mainloop()   # keeps the window open (notebook step 1)
