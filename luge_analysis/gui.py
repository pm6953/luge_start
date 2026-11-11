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

# Matplotlib must use the Tk backend to be shown inside the window
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from . import config
from .demo_data import generate_demo_data
from .imu_processing import load_imu_csv
from .synchronization import synchronize
from .video_tracking import track_video


class LugeStartApp:

    def __init__(self, window):
        self.window = window
        self.window.title(config.WINDOW_TITLE)
        self.window.geometry(config.WINDOW_SIZE)

        # The measured data (None as long as nothing is loaded)
        self.video = None
        self.imu = None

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
            self.video = track_video(path, progress_callback=self.show_progress)
        except Exception as error:
            messagebox.showerror("Video error", str(error))
            return
        self.status.set(f"Video loaded: {os.path.basename(path)}")
        self.update_measurement()

    def open_imu(self, path=None):
        if path is None:
            path = filedialog.askopenfilename(title="Open IMU CSV",
                                              filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
            if not path:
                return
        try:
            self.imu = load_imu_csv(path)
        except Exception as error:
            messagebox.showerror("IMU error", str(error))
            return
        self.status.set(f"IMU loaded: {os.path.basename(path)}")
        self.update_measurement()

    def load_demo(self):
        """Create synthetic test data (see demo_data.py) and load it."""
        self.status.set("Creating demo data ...")
        self.window.update()
        paths = generate_demo_data("demo_data")
        self.open_imu(paths["imu"])
        self.open_video(paths["video"])

    def show_progress(self, frame, n_frames):
        """Called by track_video for every frame -> show the progress."""
        if frame % 10 == 0:
            self.status.set(f"Tracking marker ... frame {frame} / {n_frames}")
            self.window.update()   # redraw the window so that the text is visible

    # -------------------------------------------------------------------------
    # Synchronize and plot
    # -------------------------------------------------------------------------
    def update_measurement(self):
        """As soon as video AND IMU are loaded: synchronize and plot."""
        if self.video is None or self.imu is None:
            return   # still waiting for the second file

        try:
            t_video_event, t_imu_event, offset = synchronize(self.video, self.imu)
        except Exception as error:
            messagebox.showerror("Synchronization error", str(error))
            return

        # Remove old plots
        for ax in (self.ax_position, self.ax_acc, self.ax_gyro):
            ax.clear()

        # Plot 1: marker position from the camera
        self.ax_position.plot(self.video["t_sync"], self.video["x"], label="x")
        self.ax_position.plot(self.video["t_sync"], self.video["y"], label="y")
        self.ax_position.set_ylabel("position [m]")
        self.ax_position.set_title("Synchronized signals  (t = 0: maximum extension)")

        # Plot 2: accelerations from the IMU
        for key, label in (("ax", "a_x"), ("ay", "a_y"), ("az", "a_z")):
            self.ax_acc.plot(self.imu["t_sync"], self.imu[key], label=label)
        self.ax_acc.set_ylabel("acceleration [m/s²]")

        # Plot 3: angular velocities from the IMU
        for key, label in (("gx", "ω_x"), ("gy", "ω_y"), ("gz", "ω_z")):
            self.ax_gyro.plot(self.imu["t_sync"], self.imu[key], label=label)
        self.ax_gyro.set_ylabel("angular velocity [rad/s]")
        self.ax_gyro.set_xlabel("synchronized time [s]")

        # Mark the event (t = 0) in all plots, add grid and legend
        for ax in (self.ax_position, self.ax_acc, self.ax_gyro):
            ax.axvline(0, color="red", linestyle="--", label="max extension")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=8)

        # Show only the time range of the video (the IMU recording is longer)
        self.ax_gyro.set_xlim(self.video["t_sync"][0], self.video["t_sync"][-1])
        self.canvas.draw()

        self.status.set(f"Max extension: video t = {t_video_event:.3f} s, "
                        f"IMU t = {t_imu_event:.3f} s  ->  offset = {offset:.3f} s")


def run_app():
    window = tk.Tk()
    LugeStartApp(window)
    window.mainloop()   # keeps the window open (notebook step 1)
