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
    MeasurementTab    the "Measurement" tab with up to four plots
    AnalysisTab       the "Analysis" tab (empty for now)
    SignalPlot        one plot + a checkbox for the plot + one checkbox per signal

The plots show ONLY what the other modules deliver:
    Camera                x, y                 from track_video           (Ines)
    Forward acceleration  a_forward            from forward_acceleration  (Julius)
                          + IMU event          from detect_imu_event      (Julius)
    Acceleration          a_x, a_y, a_z [m/s²] from filter_imu_csv        (Julius)
    Angular velocity      ω_x, ω_y, ω_z [°/s]  from filter_imu_csv        (Julius)
Each plot can be switched on / off with the checkbox in its group title
(Acceleration and Angular velocity are off at the start).

Window layout:
    Recording: [test_1 v] [Load data]              [Open video] [Open IMU CSV]
    +-- Measurement | Analysis -----------------------------------------+
    | [x]Camera: x y | [x]Forward: a_forward | [ ]Acc: ... | [ ]ω: ...  |
    |  only the ticked plots, below each other on one time axis         |
    +-------------------------------------------------------------------+
    status line
"""

import os
import time
import tkinter as tk
import warnings
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk   # Pillow is installed together with matplotlib

# Matplotlib must use the Tk backend to be shown inside the window
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from . import config
from . import storage
from .event_detection.imu import detect_imu_event, forward_acceleration
from .report import MARKER_TEXT_BOX
from .imu_processing import filter_imu_csv
from .models import ImuData, SynchronizedMeasurement, VideoTrack
from .synchronization import movement_time_range, synchronize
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
    fps = track.get("fps")
    if fps is None and len(t) > 1:
        fps = 1.0 / np.median(np.diff(t))
    return VideoTrack(t=t, x=track["x"], y=track["y"],
                      fps=fps if fps is not None else float("nan"))


IMU_CHANNELS = ("t", "ax", "ay", "az", "gx", "gy", "gz")


def _is_filtered_imu_csv(path):
    """True if the file already has the project format  t, ax, ay, az, gx, gy, gz."""
    with open(path, encoding="utf-8") as file:
        header = file.readline().strip().split(",")
    return all(name in header for name in IMU_CHANNELS)


def load_imu(path):
    """
    IMU CSV file -> ImuData.
        *_filtered.csv (t, ax, ..., gz)  -> read directly
        raw Xsens DOT export             -> filter_imu_csv from Julius
                                            (saves <name>_filtered.csv next to the raw file)
    """
    if _is_filtered_imu_csv(path):
        table = pd.read_csv(path)
    else:
        try:
            table = filter_imu_csv(path, save=True)
        except PermissionError:      # folder is write-protected -> filter without saving
            table = filter_imu_csv(path, save=False)
    return ImuData(t=table["t"].to_numpy(),
                   acc=table[["ax", "ay", "az"]].to_numpy(),
                   gyro=table[["gx", "gy", "gz"]].to_numpy())


def synchronize_measurement(video, imu):
    """
    VideoTrack + ImuData -> (SynchronizedMeasurement, list of warning texts)
    (uses synchronize from Ines).
    """
    video_dict = {"t": video.t, "x": video.x, "y": video.y}
    imu_dict = {"t": imu.t,
                "ax": imu.acc[:, 0], "ay": imu.acc[:, 1], "az": imu.acc[:, 2],
                "gx": imu.gyro[:, 0], "gy": imu.gyro[:, 1], "gz": imu.gyro[:, 2]}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t_video_event, t_imu_event, _offset = synchronize(video_dict, imu_dict)
    measurement = SynchronizedMeasurement(video=video, imu=imu,
                                          t_video_event=float(t_video_event),
                                          t_imu_event=float(t_imu_event))
    return measurement, [str(w.message) for w in caught]


def imu_forward_signal(imu):
    """
    ImuData -> (forward acceleration [m/s²], IMU event time [s] on the IMU clock)
    (uses forward_acceleration and detect_imu_event from Julius).
    """
    imu_dict = {"t": imu.t, "ax": imu.acc[:, 0], "ay": imu.acc[:, 1], "az": imu.acc[:, 2]}
    return forward_acceleration(imu_dict), detect_imu_event(imu_dict)


VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")
PLAYBACK_SPEEDS = (0.1, 0.25, 0.5, 0.75, 1, 1.5, 2)   # choices in the "Speed" list


def find_recordings():
    """
    Saved recordings in the data folders, matched by file name:
        data/Video_recordings/test_1.mp4  +  data/imu/test_1.csv  ->  "test_1"
    The raw IMU CSV is preferred (it is filtered when loading); if only
    test_1_filtered.csv exists, that one is used.
    Returns {name: {"video": path or None, "imu": path or None}}, sorted by name.
    """
    recordings = {}

    def entry(name):
        return recordings.setdefault(name, {"video": None, "imu": None})

    if os.path.isdir(config.VIDEO_FOLDER):
        for file in os.listdir(config.VIDEO_FOLDER):
            name, ext = os.path.splitext(file)
            if ext.lower() in VIDEO_EXTENSIONS:
                entry(name)["video"] = os.path.join(config.VIDEO_FOLDER, file)

    if os.path.isdir(config.IMU_FOLDER):
        files = sorted(f for f in os.listdir(config.IMU_FOLDER) if f.lower().endswith(".csv"))
        for file in files:
            name = os.path.splitext(file)[0]
            path = os.path.join(config.IMU_FOLDER, file)
            if name.endswith("_filtered"):
                name = name[:-len("_filtered")]
                if entry(name)["imu"] is None:      # only if there is no raw file
                    entry(name)["imu"] = path
            else:
                entry(name)["imu"] = path

    def sort_key(name):
        # test_2 before test_10
        prefix, _, number = name.rpartition("_")
        return (prefix, int(number)) if number.isdigit() else (name, -1)

    return {name: recordings[name] for name in sorted(recordings, key=sort_key)}


def recording_label(name, files):
    """Text in the list, e.g. 'test_3  (video only)'."""
    if files["video"] is None:
        return f"{name}  (IMU only)"
    if files["imu"] is None:
        return f"{name}  (video only)"
    return name


# =============================================================================
# One plot with checkboxes
# =============================================================================
class SignalPlot:
    """
    One matplotlib axes that shows several signals over time, plus
        - one checkbox in the group title to show / hide the WHOLE plot
        - one checkbox per signal to show / hide this line
    self.ax is None while the plot is hidden.
    """

    def __init__(self, title, ylabel, signal_names, redraw, toggle_plot, shown=True):
        self.ax = None                     # set by MeasurementTab._build_axes
        self.title = title                 # also the title of the checkbox group
        self.ylabel = ylabel               # axis label incl. unit
        self.signal_names = signal_names   # e.g. ("a_x", "a_y", "a_z")
        self.redraw = redraw               # function that redraws the canvas
        self.toggle_plot = toggle_plot     # function called when the plot is shown / hidden
        self.lines = {}                    # signal name -> matplotlib line
        # True = the whole plot is shown
        self.shown = tk.BooleanVar(value=shown)
        # One BooleanVar per signal: True = visible. Kept when new data is loaded.
        self.visible = {name: tk.BooleanVar(value=True) for name in signal_names}

    def build_checkboxes(self, parent):
        """Create a group of checkboxes inside parent and return it."""
        # The title of the group is itself a checkbox: plot on / off
        title_box = ttk.Checkbutton(parent, text=self.title, variable=self.shown,
                                    command=self.toggle_plot)
        group = ttk.LabelFrame(parent, labelwidget=title_box)
        for name in self.signal_names:
            ttk.Checkbutton(group, text=name, variable=self.visible[name],
                            command=self.on_checkbox).pack(side="left", padx=4)
        return group

    def draw(self, t, signals, empty_text, event_time=None, event_label=""):
        """
        Draw the signals.
            t            time axis [s], shape (N,)  (None = no data)
            signals      array of shape (N, number of signals)
            empty_text   text shown when there is no data
            event_time   time of a detected event [s] -> red dashed line (None = none)
            event_label  legend text of the event line
        """
        self.lines = {}
        ax = self.ax
        if ax is None:          # plot is hidden
            return
        ax.clear()
        ax.set_ylabel(self.ylabel)
        ax.grid(True, alpha=0.3)

        if t is None:
            ax.text(0.5, 0.5, empty_text, transform=ax.transAxes,
                    ha="center", va="center", color="gray")
            return

        for i, name in enumerate(self.signal_names):
            (self.lines[name],) = ax.plot(t, signals[:, i], label=name)
        if event_time is not None:
            ax.axvline(event_time, color="red", linestyle="--", label=event_label)
        self.apply_visibility()

    def apply_visibility(self):
        """Show / hide the lines according to the checkboxes, update legend and y range."""
        if self.ax is None:
            return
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
    """Two plots on a common time axis: marker position (video), forward acceleration (IMU)."""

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
        # The frames are shown as a picture in a Label (much faster than matplotlib).
        # pack_propagate(False): the area keeps its size, whatever the picture size is.
        self.video_area = tk.Frame(self.video_panel, width=400, height=300, bg="black")
        self.video_area.pack(fill="both", expand=True)
        self.video_area.pack_propagate(False)
        self.video_label = tk.Label(self.video_area, bg="black", fg="gray")
        self.video_label.place(relx=0.5, rely=0.5, anchor="center")
        self.video_photo = None        # keep a reference, otherwise Tk deletes the picture
        self.last_frame = None         # last shown frame (BGR), redrawn on resize
        self.video_area.bind("<Configure>", self._on_video_resize)
        self.play_start_wall = 0.0     # wall clock time when Play was pressed [s]
        self.play_start_frame = 0      # frame shown when Play was pressed
        self.plot_background = None    # saved picture of the plots (for the fast cursor)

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
        # The plots start at t = 0 (start of the shown recording), NOT at the
        # synchronization event. Conversion between the clocks:
        #   plot time = video.t - video_shift
        #   plot time = t_sync  - sync_shift   (t_sync: event = 0, used for markers / saving)
        self.video_shift = 0.0
        self.sync_shift = 0.0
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
        # Playback speed: 1x = real time, 0.5x = slow motion, 2x = fast
        self.speed = 1.0
        self.speed_choice = tk.StringVar(value="1x")
        speed_box = ttk.Combobox(video_buttons, textvariable=self.speed_choice,
                                 values=[f"{s:g}x" for s in PLAYBACK_SPEEDS],
                                 state="readonly", width=6)
        speed_box.pack(side="right")
        speed_box.bind("<<ComboboxSelected>>", self._on_speed_change)
        ttk.Label(video_buttons, text="Speed:").pack(side="right", padx=(0, 4))
        self._show_video_placeholder("Open a video to play it")

        # ---- markers (e.g. "1st push"), saved together with the measurement ----
        # Each marker: {"t_sync": time on the synchronized axis [s], "label": text}
        self.markers = []
        self.marker_artists = []          # lines + texts in the plots
        self.on_markers_changed = None    # function called after add / delete
        marker_frame = ttk.LabelFrame(self.video_panel, text="Markers", padding=4)
        marker_frame.pack(fill="x", pady=(8, 0))
        self.marker_list = tk.Listbox(marker_frame, height=4, activestyle="none")
        self.marker_list.pack(side="left", fill="both", expand=True)
        self.marker_list.bind("<<ListboxSelect>>", self._on_marker_select)
        marker_buttons = ttk.Frame(marker_frame)
        marker_buttons.pack(side="left", fill="y", padx=(6, 0))
        ttk.Button(marker_buttons, text="Add marker", command=self.add_marker).pack(fill="x")
        ttk.Button(marker_buttons, text="Delete", command=self.delete_marker).pack(
            fill="x", pady=(4, 0))

        # ---- figure (notebook step 5) ------------------------------------------
        # The shown plots are below each other and share the time axis (sharex)
        self.figure = Figure(figsize=(6, 4), dpi=100, layout="constrained")
        self.axes = ()
        graph_panel = ttk.Frame(content)
        graph_panel.grid(row=0, column=1, sticky="nsew")
        self.canvas = FigureCanvasTkAgg(self.figure, master=graph_panel)

        redraw = self.canvas.draw_idle
        toggle = self.on_plot_toggled
        self.position_plot = SignalPlot("Camera", "position [m]", ("x", "y"), redraw, toggle)
        self.forward_plot = SignalPlot("Forward acceleration (IMU)", "acceleration [m/s²]",
                                       ("a_forward",), redraw, toggle)
        self.acc_plot = SignalPlot("Acceleration (IMU)", "acceleration [m/s²]",
                                   ("a_x", "a_y", "a_z"), redraw, toggle, shown=False)
        self.gyro_plot = SignalPlot("Angular velocity (IMU)", "angular velocity [°/s]",
                                    ("ω_x", "ω_y", "ω_z"), redraw, toggle, shown=False)
        self.plots = (self.position_plot, self.forward_plot, self.acc_plot, self.gyro_plot)
        self.last_data = (None, None, None)    # (video, imu, measurement) of the last show()

        # ---- checkboxes above the plots ----------------------------------------
        controls = ttk.Frame(graph_panel)
        controls.pack(fill="x", pady=(6, 0))
        for plot in self.plots:
            plot.build_checkboxes(controls).pack(side="left", padx=(0, 10))

        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._build_axes()
        self.canvas.mpl_connect("button_press_event", self._on_graph_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_graph_motion)
        self.canvas.mpl_connect("button_release_event", self._on_graph_release)
        self.canvas.mpl_connect("draw_event", self._on_plots_drawn)
        self.show(video=None, imu=None, measurement=None)

    def _build_axes(self):
        """Create one axes per shown plot (below each other, common time axis)."""
        self.figure.clear()
        shown = [plot for plot in self.plots if plot.shown.get()]
        for plot in self.plots:
            plot.ax = None
            plot.lines = {}
        if not shown:
            # Nothing selected: one empty axes, so title, cursor and markers still work
            ax = self.figure.add_subplot(1, 1, 1)
            ax.text(0.5, 0.5, "No plot selected - tick a plot above",
                    transform=ax.transAxes, ha="center", va="center", color="gray")
            ax.set_yticks([])
            self.axes = (ax,)
            return
        axes = self.figure.subplots(len(shown), 1, sharex=True, squeeze=False)[:, 0]
        for plot, ax in zip(shown, axes):
            plot.ax = ax
        self.axes = tuple(axes)

    def on_plot_toggled(self):
        """A plot was switched on / off: new layout, draw the same data again."""
        self._build_axes()
        self.show(*self.last_data)

    def _show_video_placeholder(self, text):
        self.last_frame = None
        self.video_photo = None
        self.video_label.configure(image="", text=text)

    def _display_frame(self, frame):
        """Scale the frame (BGR) to the video area, keep the aspect ratio, and show it."""
        self.last_frame = frame
        area_w, area_h = self.video_area.winfo_width(), self.video_area.winfo_height()
        frame_h, frame_w = frame.shape[:2]
        if area_w < 10 or area_h < 10:          # window not drawn yet
            area_w, area_h = 400, 300
        scale = min(area_w / frame_w, area_h / frame_h)
        size = (max(1, int(frame_w * scale)), max(1, int(frame_h * scale)))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        image = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        self.video_photo = ImageTk.PhotoImage(image)
        self.video_label.configure(image=self.video_photo, text="")

    def _on_video_resize(self, _event):
        if self.last_frame is not None:
            self._display_frame(self.last_frame)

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

    def show_frame(self, frame_index, frame=None):
        """
        Display a frame and update the seek slider and the cursor in the plots.
        frame = None -> jump to frame_index in the file (slow, used for seeking).
        frame given  -> this frame was already read in order (fast, used while playing).
        """
        if self.video_capture is None or self.frame_count == 0:
            return
        frame_index = max(0, min(int(frame_index), self.frame_count - 1))
        if frame is None:
            self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = self.video_capture.read()
            if not success:
                raise RuntimeError(f"Could not read video frame {frame_index}.")
        self.current_frame = frame_index
        self._display_frame(frame)
        self.updating_seek = True
        try:
            self.seek_scale.set(frame_index)
        finally:
            self.updating_seek = False
        self.frame_label.set(
            f"Frame {frame_index + 1} / {self.frame_count}  "
            f"({frame_index / self.video_fps:.2f} s)")
        if self.current_video is not None and frame_index < len(self.current_video.t):
            self._set_cursor_position(self.current_video.t[frame_index] - self.video_shift)

    def _frame_range(self):
        """(first, last) frame index of the video inside the shown time range of the plots.

        Before the start and after the sled has left the picture nothing interesting happens,
        so Play and the slider only use the frames of the shown range (synchronized view).
        """
        if self.current_video is None or not len(self.current_video.t) or self.frame_count == 0:
            return 0, max(0, self.frame_count - 1)
        t_plot = self.current_video.t - self.video_shift
        first = int(np.searchsorted(t_plot, self.timeline_start - 1e-9))
        last = int(np.searchsorted(t_plot, self.timeline_end + 1e-9)) - 1
        first = min(max(0, first), self.frame_count - 1)
        last = min(max(first, last), self.frame_count - 1)
        return first, last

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
            first, last = self._frame_range()
            if not first <= self.current_frame < last:       # outside or at the end: from the start
                self.show_frame(first)
        elif self.cursor_time >= self.timeline_end:
            self._set_cursor_position(self.timeline_start)
        self.playing = True
        self.play_start_wall = time.perf_counter()
        self.play_start_frame = self.current_frame
        self._play_next()

    def _on_speed_change(self, _event=None):
        """New speed from the list; while playing, continue from the current frame."""
        self.speed = float(self.speed_choice.get().rstrip("x"))
        self.play_start_wall = time.perf_counter()
        self.play_start_frame = self.current_frame

    def _play_next(self):
        """
        Show the frame that belongs to the real time since Play was pressed, so
        the video runs at its normal speed. If the computer is too slow, frames
        are skipped (grab() without decoding) instead of slowing the video down.
        After showing frame i the file is always positioned at frame i + 1.
        """
        if not self.playing:
            return
        if self.video_capture is not None and self.frame_count:
            elapsed = time.perf_counter() - self.play_start_wall
            target = self.play_start_frame + int(elapsed * self.video_fps * self.speed)
            last = self._frame_range()[1]
            target = min(target, last)
            if target > self.current_frame:
                for _ in range(target - self.current_frame - 1):   # skip frames if late
                    self.video_capture.grab()
                success, frame = self.video_capture.read()
                if not success:
                    self.stop()
                    return
                self.show_frame(target, frame)
            if self.current_frame >= last:                     # end of the shown range
                self.stop()
                return
            # wait until the next frame is due
            next_due = self.play_start_wall + (
                self.current_frame + 1 - self.play_start_frame) / (self.video_fps * self.speed)
            interval_ms = max(1, int((next_due - time.perf_counter()) * 1000))
        else:
            next_time = min(self.cursor_time + self.speed / 30, self.timeline_end)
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
        self._draw_cursor()

    def _on_plots_drawn(self, _event):
        """After every full redraw of the plots: save the picture without the cursor."""
        self.plot_background = self.canvas.copy_from_bbox(self.figure.bbox)
        self._draw_cursor()

    def _draw_cursor(self):
        """
        Fast cursor ("blitting"): put back the saved picture of the plots and
        draw only the cursor lines on top, instead of redrawing all three plots.
        """
        if self.plot_background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self.plot_background)
        for line in self.cursor_lines:
            line.axes.draw_artist(line)
        self.canvas.blit(self.figure.bbox)

    def _seek_video_to_cursor(self, time_value):
        if self.video_capture is None or self.current_video is None or not len(self.current_video.t):
            self._set_cursor_position(time_value)
            return
        video_time = time_value + self.video_shift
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
            measurement  SynchronizedMeasurement -> common time axis, sync event marked
            otherwise    the single loaded VideoTrack / ImuData on its own clock
        """
        # ---- plot time: every plot starts at t = 0 ------------------------------
        # synchronized: t = 0 is the start of the range where BOTH devices
        #               recorded; the event (t_sync = 0) is only the reference
        #               for the synchronization and is shown as a red line
        # otherwise:    t = 0 is the first sample of each device
        if measurement is not None:
            video, imu = measurement.video, measurement.imu
            synchronized = True
            # plot time 0 = start of the interesting part (shortly before the sled moves)
            shown_start, shown_end = movement_time_range(measurement.video_t_sync, video.x,
                                                         measurement.imu_t_sync)
            self.sync_shift = shown_start
            self.video_shift = measurement.t_video_event + self.sync_shift
            imu_shift = measurement.t_imu_event + self.sync_shift
        else:
            synchronized = False
            self.sync_shift = 0.0
            self.video_shift = float(video.t[0]) if video is not None and len(video.t) else 0.0
            imu_shift = float(imu.t[0]) if imu is not None and len(imu.t) else 0.0
        t_video = video.t - self.video_shift if video is not None else None
        t_imu = imu.t - imu_shift if imu is not None else None
        self.current_video = video
        self.current_measurement = measurement
        self.last_data = (video, imu, measurement)

        # ---- plot 1: x, y from the video tracking -------------------------------
        position = np.column_stack([video.x, video.y]) if video is not None else None
        self.position_plot.draw(
            t_video, position, "No video loaded",
            event_time=-self.sync_shift if synchronized else None,
            event_label=f"sync event (t = {-self.sync_shift:.2f} s)")

        # ---- plot 2: forward acceleration + IMU event ----------------------------
        a_forward = imu_event = event_line = None
        if imu is not None:
            a_forward, imu_event = imu_forward_signal(imu)     # imu_event on the IMU clock
            if measurement is not None:
                imu_event = measurement.t_imu_event            # the event after the fine adjustment
            event_line = imu_event - imu_shift
        self.forward_plot.draw(
            t_imu, a_forward[:, None] if a_forward is not None else None,
            "No IMU data loaded", event_time=event_line,
            event_label=f"IMU event (IMU clock {imu_event:.2f} s)" if imu_event is not None else "")

        # ---- plot 3 + 4: a_x, a_y, a_z and ω_x, ω_y, ω_z (filtered IMU data) ------
        self.acc_plot.draw(t_imu, imu.acc if imu is not None else None, "No IMU data loaded")
        self.gyro_plot.draw(t_imu, imu.gyro if imu is not None else None, "No IMU data loaded")

        # ---- title, time axis label and time range ---------------------------
        top_ax, bottom_ax = self.axes[0], self.axes[-1]
        if synchronized:
            top_ax.set_title("Synchronized signals  (red line: sync event)")
            bottom_ax.set_xlabel("synchronized time [s]")
            # Only the interesting part, where BOTH devices recorded (starts at 0)
            start = 0.0
            end = shown_end - self.sync_shift
            if start < end:
                bottom_ax.set_xlim(start, end)
        elif video is not None and imu is not None:
            top_ax.set_title("Not synchronized - each signal on its own clock")
            bottom_ax.set_xlabel("time since the start of each device [s]")
            start = 0.0
            end = max(t_video[-1], t_imu[-1])
            bottom_ax.set_xlim(start, end)
        elif video is not None:
            top_ax.set_title("Not synchronized - open the IMU CSV too")
            bottom_ax.set_xlabel("time since the start of the video [s]")
            start, end = 0.0, t_video[-1]
            bottom_ax.set_xlim(start, end)
        elif imu is not None:
            top_ax.set_title("Not synchronized - open the video too")
            bottom_ax.set_xlabel("time since the start of the IMU recording [s]")
            start, end = 0.0, t_imu[-1]
            bottom_ax.set_xlim(start, end)
        else:
            top_ax.set_title("Choose a recording and press 'Load data'")
            bottom_ax.set_xlabel("time [s]")
            start = end = 0.0

        self.timeline_start, self.timeline_end = float(start), float(end)
        # animated=True: the cursor is not part of the saved plot picture, it is
        # drawn on top by _draw_cursor (fast during playback)
        self.cursor_lines = [
            ax.axvline(0, color="#1f77b4", linewidth=1.5, zorder=5, animated=True)
            for ax in self.axes
        ]
        self.plot_background = None    # old picture is outdated -> wait for the next draw
        if video is not None and self.video_capture is not None and len(video.t) and self.frame_count:
            # the slider only covers the shown range; outside it -> go to its first frame
            first, last = self._frame_range()
            self.seek_scale.configure(from_=first, to=last)
            if first <= self.current_frame <= last:
                self._set_cursor_position(video.t[self.current_frame] - self.video_shift)
            else:
                self.stop()
                self.show_frame(first)
        else:
            if self.timeline_start <= self.cursor_time <= self.timeline_end:
                cursor_time = self.cursor_time
            else:
                cursor_time = self.timeline_start
            self._set_cursor_position(cursor_time)

        self.marker_artists = []          # ax.clear() has removed the old ones
        self._fill_marker_list()          # sync_shift may have changed
        self._draw_markers()
        self.canvas.draw_idle()

    # -------------------------------------------------------------------------
    # Markers
    # -------------------------------------------------------------------------
    def set_markers(self, markers):
        """Replace all markers (e.g. after loading a saved measurement)."""
        self.markers = sorted(markers, key=lambda m: m["t_sync"])
        self._markers_changed(notify=False)

    def add_marker(self):
        """Add a marker at the current cursor position, the user types the label."""
        if self.current_measurement is None:
            messagebox.showinfo("Add marker", "Markers need a synchronized measurement:\n"
                                              "load a recording with video AND IMU first.")
            return
        label = simpledialog.askstring(
            "Add marker", f"Label for the marker at t = {self.cursor_time:.2f} s:",
            initialvalue="1st push", parent=self)
        if not label:             # cancelled or empty
            return
        self.markers.append({"t_sync": round(self.cursor_time + self.sync_shift, 4),
                             "label": label.strip()})
        self.markers.sort(key=lambda m: m["t_sync"])
        self._markers_changed()

    def delete_marker(self):
        selection = self.marker_list.curselection()
        if not selection:
            messagebox.showinfo("Delete marker", "Select a marker in the list first.")
            return
        del self.markers[selection[0]]
        self._markers_changed()

    def _on_marker_select(self, _event):
        """Jump with video and cursor to the selected marker."""
        selection = self.marker_list.curselection()
        if selection:
            self.stop()
            self._seek_video_to_cursor(self.markers[selection[0]]["t_sync"] - self.sync_shift)

    def _fill_marker_list(self):
        """Marker list with the times on the plot axis (not t_sync)."""
        self.marker_list.delete(0, "end")
        for m in self.markers:
            self.marker_list.insert("end", f"{m['t_sync'] - self.sync_shift:.2f} s   {m['label']}")

    def _markers_changed(self, notify=True):
        self._fill_marker_list()
        self._draw_markers()
        self.canvas.draw_idle()
        if notify and self.on_markers_changed is not None:
            self.on_markers_changed()

    def _draw_markers(self):
        """Purple dotted line in every plot, label in the top plot."""
        for artist in self.marker_artists:
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass          # already removed by ax.clear()
        self.marker_artists = []
        if self.current_measurement is None:
            return
        for m in self.markers:
            t_plot = m["t_sync"] - self.sync_shift
            for ax in self.axes:
                self.marker_artists.append(
                    ax.axvline(t_plot, color="purple", linestyle=":", linewidth=1.5))
            self.marker_artists.append(self.axes[0].text(
                t_plot, 0.98, " " + m["label"], transform=self.axes[0].get_xaxis_transform(),
                rotation=90, va="top", ha="right", fontsize=8, color="purple",
                zorder=10, bbox=MARKER_TEXT_BOX))


# =============================================================================
# "Analysis" tab
# =============================================================================
class AnalysisTab(ttk.Frame):
    """Placeholder: the tab exists, the content follows later."""

    def __init__(self, parent):
        super().__init__(parent)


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
        self.sync_warnings = []    # warnings of the synchronization (texts)
        self.sync_error = None     # error text if the synchronization failed
        self.video_path = None     # file of the loaded video (copied when saving)
        self.imu_path = None       # file of the loaded IMU data
        self.recording_name = "measurement"   # default name when saving

        # Status text at the bottom of the window (StringVar, notebook step 4)
        self.status = tk.StringVar(value="Choose a recording and press 'Load data'.")

        # ---- row of buttons ----------------------------------------------------
        button_row = tk.Frame(window)
        button_row.pack(fill="x", padx=10, pady=10)
        # Recordings from the data folder and saved measurements -> "Load data"
        tk.Label(button_row, text="Recording:").pack(side="left")
        self.recordings = {}       # label in the list -> ("raw", files) or ("saved", folder)
        self.recording_choice = tk.StringVar()
        self.recording_box = ttk.Combobox(button_row, textvariable=self.recording_choice,
                                          state="readonly", width=38,
                                          postcommand=self.refresh_recording_list)
        self.recording_box.pack(side="left", padx=(4, 4))
        tk.Button(button_row, text="Load data", command=self.load_recording).pack(side="left")
        tk.Button(button_row, text="Save measurement",
                  command=self.save_measurement).pack(side="left", padx=(10, 0))
        self.refresh_recording_list()
        # Single files from anywhere on the computer
        tk.Button(button_row, text="Open IMU CSV", command=self.open_imu).pack(side="right")
        tk.Button(button_row, text="Open video", command=self.open_video).pack(side="right", padx=10)

        # ---- tabs (notebook step 6) --------------------------------------------
        notebook = ttk.Notebook(window)
        notebook.pack(fill="both", expand=True, padx=10)
        self.measurement_tab = MeasurementTab(notebook)
        notebook.add(self.measurement_tab, text="Measurement")
        self.analysis_tab = AnalysisTab(notebook)
        notebook.add(self.analysis_tab, text="Analysis")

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
    def open_video(self, path=None, update=True):
        if path is None:
            path = filedialog.askopenfilename(title="Open video",
                                              initialdir=config.VIDEO_FOLDER,
                                              filetypes=[("Video", "*.mp4 *.avi *.mov"),
                                                         ("All files", "*.*")])
            if not path:          # user pressed "Cancel"
                return False
        try:
            video = load_video(path, progress_callback=self.show_progress)
            self.measurement_tab.set_video(path, video)
        except Exception as error:
            messagebox.showerror("Video error", f"Could not load the video:\n{error}")
            self.status.set("Video could not be loaded.")
            return False
        self.video = video
        self.video_path = path
        self.recording_name = os.path.splitext(os.path.basename(path))[0]
        self.measurement_tab.set_markers([])     # markers belong to the old measurement
        self.status.set(f"Video loaded: {os.path.basename(path)} "
                        f"({len(self.video.t)} frames, {self.video.fps:.0f} fps)")
        if update:
            self.update_measurement()
        return True

    def open_imu(self, path=None, update=True):
        if path is None:
            path = filedialog.askopenfilename(title="Open IMU CSV",
                                              initialdir=config.IMU_FOLDER,
                                              filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
            if not path:
                return False
        try:
            self.imu = load_imu(path)
        except Exception as error:
            messagebox.showerror("IMU error", f"Could not load the IMU file:\n{error}")
            self.status.set("IMU file could not be loaded.")
            return False
        self.imu_path = path
        self.measurement_tab.set_markers([])     # markers belong to the old measurement
        self.status.set(f"IMU loaded: {os.path.basename(path)} ({len(self.imu.t)} samples)")
        if update:
            self.update_measurement()
        return True

    def refresh_recording_list(self):
        """Look into the data folders again (new files are found without restarting)."""
        self.recordings = {}
        for name, files in find_recordings().items():
            self.recordings[recording_label(name, files)] = ("raw", files)
        for folder in storage.find_saved_measurements(config.SAVED_FOLDER):
            self.recordings[f"[saved] {os.path.basename(folder)}"] = ("saved", folder)
        labels = list(self.recordings)
        self.recording_box["values"] = labels
        if labels and self.recording_choice.get() not in labels:
            self.recording_choice.set(labels[0])

    def load_recording(self):
        """Load the recording chosen in the list (raw files or a saved measurement)."""
        self.refresh_recording_list()
        label = self.recording_choice.get()
        if label not in self.recordings:
            messagebox.showinfo("Load data", "No recording found in the data folder.")
            return
        kind, source = self.recordings[label]

        # Forget the previous recording completely
        self.video = self.imu = None
        self.measurement = None
        self.video_path = self.imu_path = None
        self.measurement_tab.set_video(None)
        self.measurement_tab.set_markers([])

        if kind == "saved":
            self.load_saved(source)
            return

        name = label.split(" ")[0]
        loaded = []
        if source["video"] is not None and self.open_video(source["video"], update=False):
            loaded.append(os.path.basename(source["video"]))
        if source["imu"] is not None and self.open_imu(source["imu"], update=False):
            loaded.append(os.path.basename(source["imu"]))
        self.recording_name = name
        self.status.set(f"{name}: loaded " + (" + ".join(loaded) if loaded else "nothing"))
        self.update_measurement()

    def load_saved(self, folder):
        """Load a measurement saved with "Save measurement" (no tracking needed)."""
        try:
            measurement, video_path, markers, info = storage.load_measurement(folder)
            self.measurement_tab.set_video(video_path, measurement.video)
        except Exception as error:
            messagebox.showerror("Load error", f"Could not load the saved measurement:\n{error}")
            self.status.set("Saved measurement could not be loaded.")
            return
        self.video, self.imu = measurement.video, measurement.imu
        self.measurement = measurement
        self.video_path = video_path
        self.imu_path = None
        self.recording_name = info.get("name", "measurement")
        self.sync_warnings = list(info.get("sync_warnings", []))
        self.sync_error = None
        self.measurement_tab.set_markers(markers)
        self.refresh_plots()
        self.status.set(f"Saved measurement loaded: {os.path.basename(folder)} "
                        f"({len(markers)} markers"
                        + (", no video file)" if video_path is None else ")"))

    def save_measurement(self):
        """Save video, signals and markers into a new folder in data/saved."""
        if self.measurement is None:
            messagebox.showinfo("Save measurement",
                                "Nothing to save: load a recording with video AND IMU first "
                                "(the synchronization must have worked).")
            return
        name = simpledialog.askstring("Save measurement", "Name of the measurement:",
                                      initialvalue=self.recording_name, parent=self.window)
        if not name:
            return
        try:
            folder = storage.save_measurement(
                config.SAVED_FOLDER, name, self.measurement,
                video_path=self.video_path, markers=self.measurement_tab.markers,
                extra_info={"source_video": self.video_path, "source_imu": self.imu_path,
                            "sync_warnings": self.sync_warnings})
        except Exception as error:
            messagebox.showerror("Save error", f"Could not save the measurement:\n{error}")
            return
        self.refresh_recording_list()
        self.status.set(f"Saved: {folder}")
        text = (f"Measurement saved in:\n{folder}\n\n"
                "Signals and markers as CSV, plots as report.pdf, plus the video.")
        if hasattr(os, "startfile"):         # Windows: offer to open the folder
            if messagebox.askyesno("Save measurement", text + "\n\nOpen the folder now?"):
                os.startfile(folder)
        else:
            messagebox.showinfo("Save measurement", text)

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
        self.sync_warnings = []
        self.sync_error = None
        if self.video is None:
            self.status.set(self.status.get() + "  -  Please also open the video: "
                            "both files are needed for the synchronization.")
        elif self.imu is None:
            self.status.set(self.status.get() + "  -  Please also open the IMU CSV: "
                            "both files are needed for the synchronization.")
        else:
            try:
                self.measurement, self.sync_warnings = synchronize_measurement(
                    self.video, self.imu)
            except Exception as error:
                # Still show both signals, each on its own clock
                self.sync_error = str(error)
                messagebox.showwarning("Synchronization error",
                                       f"Could not synchronize video and IMU:\n{error}\n\n"
                                       "The signals are shown on their own clocks.")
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
            text = (f"Max extension: video t = {m.t_video_event:.3f} s, "
                    f"IMU t = {m.t_imu_event:.3f} s  ->  offset = {m.offset:.3f} s")
            if self.sync_warnings:
                text += "   |   Warning: " + " ".join(self.sync_warnings)
            self.status.set(text)
        elif self.sync_error is not None:
            self.status.set(f"Not synchronized ({self.sync_error}) - "
                            "video and IMU are shown on their own clocks.")


def run_app():
    window = tk.Tk()
    LugeStartApp(window)
    window.mainloop()   # keeps the window open (notebook step 1)
