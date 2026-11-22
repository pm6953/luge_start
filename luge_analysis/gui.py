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

import cv2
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

        content = ttk.Frame(self)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=4)
        content.columnconfigure(1, weight=6)
        content.rowconfigure(0, weight=1)

        # ---- video player ------------------------------------------------------
        self.video_panel = ttk.LabelFrame(content, text="Video", padding=6)
        self.video_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.video_figure = Figure(figsize=(4, 3.5), dpi=100, layout="constrained")
        self.video_ax = self.video_figure.subplots()
        self.video_ax.axis("off")
        self.video_canvas = FigureCanvasTkAgg(self.video_figure, master=self.video_panel)
        self.video_canvas.get_tk_widget().pack(fill="both", expand=True)

        self.video_capture = None
        self.frame_count = 0
        self.current_frame = 0
        self.playing = False
        self.play_after_id = None
        self.updating_seek = False
        self.video_fps = 30.0
        self.current_video = None
        self.current_measurement = None
        self.cursor_lines = []
        self.cursor_time = 0.0
        self.timeline_start = 0.0
        self.timeline_end = 0.0
        self.dragging_cursor = False
        self.frame_label = tk.StringVar(value="No video loaded")
        ttk.Label(self.video_panel, textvariable=self.frame_label).pack(fill="x")
        self.seek_scale = ttk.Scale(self.video_panel, from_=0, to=0,
                                    orient="horizontal", command=self.seek)
        self.seek_scale.pack(fill="x", pady=(2, 6))
        video_buttons = ttk.Frame(self.video_panel)
        video_buttons.pack(fill="x")
        self.play_button = ttk.Button(video_buttons, text="Play", command=self.play)
        self.play_button.pack(side="left")
        self.stop_button = ttk.Button(video_buttons, text="Stop", command=self.stop)
        self.stop_button.pack(side="left", padx=(6, 0))
        self._show_video_placeholder("Open a video to play it")

        # ---- figure (notebook step 5) ------------------------------------------
        # 3 plots below each other that share the same time axis (sharex)
        self.figure = Figure(figsize=(6, 4), dpi=100, layout="constrained")
        ax_position, ax_acc, ax_gyro = self.figure.subplots(3, 1, sharex=True)
        self.axes = (ax_position, ax_acc, ax_gyro)
        graph_panel = ttk.Frame(content)
        graph_panel.grid(row=0, column=1, sticky="nsew")
        self.canvas = FigureCanvasTkAgg(self.figure, master=graph_panel)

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
        controls = ttk.Frame(graph_panel)
        controls.pack(fill="x", pady=(6, 0))
        for plot in self.plots:
            plot.build_checkboxes(controls).pack(side="left", padx=(0, 10))

        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self._on_graph_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_graph_motion)
        self.canvas.mpl_connect("button_release_event", self._on_graph_release)
        self.show(video=None, imu=None, measurement=None)

    def _show_video_placeholder(self, text):
        self.video_ax.clear()
        self.video_ax.axis("off")
        self.video_ax.text(0.5, 0.5, text, transform=self.video_ax.transAxes,
                           ha="center", va="center", color="gray")
        self.video_canvas.draw_idle()

    def set_video(self, path, video=None):
        """Open a video for playback, or show a placeholder when there is no file."""
        new_capture = None
        if path is not None:
            new_capture = cv2.VideoCapture(path)
            if not new_capture.isOpened():
                new_capture.release()
                raise RuntimeError(f"Could not open video for playback: {path}")

        self.stop()
        if self.video_capture is not None:
            self.video_capture.release()
        self.video_capture = new_capture

        if new_capture is None:
            self.frame_count = 0
            self.current_frame = 0
            self.frame_label.set("No video file available")
            self.seek_scale.configure(from_=0, to=0, state="disabled")
            self._show_video_placeholder("No video file available")
            return

        self.frame_count = len(video.t) if video is not None else int(
            new_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.video_fps = video.fps if video is not None else new_capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(self.video_fps) or self.video_fps <= 0:
            self.video_fps = 30.0
        self.current_frame = 0
        self.seek_scale.configure(from_=0, to=max(0, self.frame_count - 1), state="normal")
        self.seek_scale.set(0)
        self.show_frame(0)

    def show_frame(self, frame_index):
        """Display a frame and update the seek slider."""
        if self.video_capture is None or self.frame_count == 0:
            return
        frame_index = max(0, min(int(frame_index), self.frame_count - 1))
        self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = self.video_capture.read()
        if not success:
            raise RuntimeError(f"Could not read video frame {frame_index}.")
        self.current_frame = frame_index
        self.video_ax.clear()
        self.video_ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.video_ax.axis("off")
        self.video_canvas.draw_idle()
        self.updating_seek = True
        try:
            self.seek_scale.set(frame_index)
        finally:
            self.updating_seek = False
        self.frame_label.set(
            f"Frame {frame_index + 1} / {self.frame_count}  "
            f"({frame_index / self.video_fps:.2f} s)")
        if self.current_video is not None and frame_index < len(self.current_video.t):
            cursor_time = self.current_video.t[frame_index]
            if self.current_measurement is not None:
                cursor_time -= self.current_measurement.t_video_event
            self._set_cursor_position(cursor_time)

    def seek(self, value):
        """Pause playback and seek to the frame selected by the user."""
        if self.video_capture is not None and not self.updating_seek:
            self.stop()
            self.show_frame(round(float(value)))

    def play(self):
        """Start or resume playback."""
        if self.playing or self.timeline_end <= self.timeline_start:
            return
        if self.video_capture is not None and self.frame_count:
            if self.current_frame >= self.frame_count - 1:
                self.show_frame(0)
        elif self.cursor_time >= self.timeline_end:
            self._set_cursor_position(self.timeline_start)
        self.playing = True
        self._play_next()

    def _play_next(self):
        if not self.playing:
            return
        if self.video_capture is not None and self.frame_count:
            next_frame = self.current_frame + 1
            if next_frame >= self.frame_count:
                self.stop()
                return
            self.show_frame(next_frame)
            interval_ms = max(1, round(1000 / self.video_fps))
        else:
            next_time = min(self.cursor_time + 1 / 30, self.timeline_end)
            self._set_cursor_position(next_time)
            if next_time >= self.timeline_end:
                self.stop()
                return
            interval_ms = 33
        self.play_after_id = self.after(interval_ms, self._play_next)

    def stop(self):
        """Pause playback at the currently displayed frame."""
        self.playing = False
        if self.play_after_id is not None:
            self.after_cancel(self.play_after_id)
            self.play_after_id = None

    def close_video(self):
        self.stop()
        if self.video_capture is not None:
            self.video_capture.release()
            self.video_capture = None

    def _set_cursor_position(self, time_value):
        self.cursor_time = float(np.clip(time_value, self.timeline_start, self.timeline_end))
        for line in self.cursor_lines:
            line.set_xdata([self.cursor_time, self.cursor_time])
        self.canvas.draw_idle()

    def _seek_video_to_cursor(self, time_value):
        if self.video_capture is None or self.current_video is None or not len(self.current_video.t):
            self._set_cursor_position(time_value)
            return
        video_time = time_value
        if self.current_measurement is not None:
            video_time += self.current_measurement.t_video_event
        frame_index = int(np.searchsorted(self.current_video.t, video_time))
        frame_index = min(frame_index, len(self.current_video.t) - 1)
        if frame_index > 0 and abs(self.current_video.t[frame_index - 1] - video_time) < abs(
                self.current_video.t[frame_index] - video_time):
            frame_index -= 1
        self.show_frame(frame_index)

    def _on_graph_press(self, event):
        if event.button != 1 or event.inaxes not in self.axes or event.xdata is None:
            return
        self.dragging_cursor = True
        self.stop()
        self._seek_video_to_cursor(event.xdata)

    def _on_graph_motion(self, event):
        if self.dragging_cursor and event.inaxes in self.axes and event.xdata is not None:
            self._seek_video_to_cursor(event.xdata)

    def _on_graph_release(self, event):
        if event.button == 1:
            self.dragging_cursor = False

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
        self.current_video = video
        self.current_measurement = measurement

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
            start, end = t_video[0], t_video[-1]
            bottom_ax.set_xlim(t_video[0], t_video[-1])
        elif imu is not None:
            top_ax.set_title("Not synchronized - open the video too")
            bottom_ax.set_xlabel("time on the IMU clock [s]")
            start, end = t_imu[0], t_imu[-1]
            bottom_ax.set_xlim(t_imu[0], t_imu[-1])
        else:
            top_ax.set_title("Open a video and an IMU CSV file, or load the demo data")
            bottom_ax.set_xlabel("time [s]")
            start = end = 0.0

        self.timeline_start, self.timeline_end = float(start), float(end)
        self.cursor_lines = [
            ax.axvline(0, color="#1f77b4", linewidth=1.5, zorder=5)
            for ax in self.axes
        ]
        if video is not None and self.video_capture is not None and len(video.t):
            cursor_time = video.t[min(self.current_frame, len(video.t) - 1)]
            if measurement is not None:
                cursor_time -= measurement.t_video_event
        elif self.timeline_start <= self.cursor_time <= self.timeline_end:
            cursor_time = self.cursor_time
        else:
            cursor_time = self.timeline_start
        self._set_cursor_position(cursor_time)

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
        self.window.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        self.measurement_tab.close_video()
        self.window.destroy()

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
            video = load_video(path, progress_callback=self.show_progress)
            self.measurement_tab.set_video(path, video)
        except Exception as error:
            messagebox.showerror("Video error", f"Could not load the video:\n{error}")
            self.status.set("Video could not be loaded.")
            return
        self.video = video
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
        self.measurement_tab.set_video(None)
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
