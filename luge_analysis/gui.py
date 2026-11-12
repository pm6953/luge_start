"""
gui.py                            Owner: Pia
======

Requirement: "GUI for the measurement with a measurement tab that shows the
synchronized signals".

Built with the building blocks from lecture notebook "02_Tkinter_GUI.ipynb":
    - tk.Tk() main window                         (step 1)
    - Buttons with callback functions             (step 3)
    - StringVar for a status text                 (step 4)
    - Matplotlib figure inside Tkinter            (step 5)
    - ttk.Notebook with a "Measurement" tab       (step 6)
    - filedialog to choose the files              (step 7)

The GUI only works with the data types from models.py
(ImuData, VideoTrack, SynchronizedMeasurement). All calls into the other
modules are collected in the section "Data sources" below - that is the only
place that has to change when the real modules are connected.

Window layout:
    [Open video] [Open IMU CSV] [Load demo data]
    +-- Measurement --------------------------------------------+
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
        measurement_tab = ttk.Frame(notebook)
        notebook.add(measurement_tab, text="Measurement")

        # ---- plot inside the measurement tab (notebook step 5) -----------------
        # 3 plots below each other that share the same time axis (sharex)
        self.figure = Figure(figsize=(6, 4), dpi=100, layout="constrained")
        self.ax_position, self.ax_acc, self.ax_gyro = self.figure.subplots(3, 1, sharex=True)
        self.canvas = FigureCanvasTkAgg(self.figure, master=measurement_tab)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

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
        self.show_measurement(measurement)

    def show_progress(self, frame, n_frames):
        """Called by the video tracking for every frame -> show the progress."""
        if frame % 10 == 0:
            self.status.set(f"Tracking marker ... frame {frame} / {n_frames}")
            self.window.update()   # redraw the window so that the text is visible

    # -------------------------------------------------------------------------
    # Synchronize and plot
    # -------------------------------------------------------------------------
    def update_measurement(self):
        """As soon as video AND IMU are loaded: synchronize and plot."""
        if self.video is None:
            self.status.set(self.status.get() + "  -  Please also open the video: "
                            "both files are needed for the synchronization.")
            return
        if self.imu is None:
            self.status.set(self.status.get() + "  -  Please also open the IMU CSV: "
                            "both files are needed for the synchronization.")
            return

        try:
            measurement = synchronize_measurement(self.video, self.imu)
        except Exception as error:
            messagebox.showerror("Synchronization error",
                                 f"Could not synchronize video and IMU:\n{error}")
            return
        self.show_measurement(measurement)

    def show_measurement(self, measurement):
        """Plot a SynchronizedMeasurement on the common time axis."""
        self.measurement = measurement
        t_video = measurement.video_t_sync
        t_imu = measurement.imu_t_sync

        # Remove old plots
        for ax in (self.ax_position, self.ax_acc, self.ax_gyro):
            ax.clear()

        # Plot 1: marker position from the camera
        self.ax_position.plot(t_video, measurement.video.x, label="x")
        self.ax_position.plot(t_video, measurement.video.y, label="y")
        self.ax_position.set_ylabel("position [m]")
        self.ax_position.set_title("Synchronized signals  (t = 0: maximum extension)")

        # Plot 2: accelerations from the IMU
        for i, label in enumerate(("a_x", "a_y", "a_z")):
            self.ax_acc.plot(t_imu, measurement.imu.acc[:, i], label=label)
        self.ax_acc.set_ylabel("acceleration [m/s²]")

        # Plot 3: angular velocities from the IMU
        for i, label in enumerate(("ω_x", "ω_y", "ω_z")):
            self.ax_gyro.plot(t_imu, measurement.imu.gyro[:, i], label=label)
        self.ax_gyro.set_ylabel("angular velocity [rad/s]")
        self.ax_gyro.set_xlabel("synchronized time [s]")

        # Mark the event (t = 0) in all plots, add grid and legend
        for ax in (self.ax_position, self.ax_acc, self.ax_gyro):
            ax.axvline(0, color="red", linestyle="--", label="max extension")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=8)

        # Show only the time range of the video (the IMU recording is longer)
        self.ax_gyro.set_xlim(t_video[0], t_video[-1])
        self.canvas.draw()

        self.status.set(f"Max extension: video t = {measurement.t_video_event:.3f} s, "
                        f"IMU t = {measurement.t_imu_event:.3f} s  ->  "
                        f"offset = {measurement.offset:.3f} s")


def run_app():
    window = tk.Tk()
    LugeStartApp(window)
    window.mainloop()   # keeps the window open (notebook step 1)
