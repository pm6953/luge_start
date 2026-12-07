"""
widgets.py - GUI building blocks: video player, time slider, plots and time cursor.
"""

import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk   # Pillow is installed together with matplotlib
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.transforms import blended_transform_factory

from .report import ACC_FORWARD_NAME

PLAYBACK_SPEEDS = (0.1, 0.25, 0.5, 0.75, 1, 1.5, 2)   # choices in the "Speed" list


# =============================================================================
# Building blocks of the Measurement tab (one class per job)
# =============================================================================
LINE_STYLES = ("-", "--", ":")    # signal 1, 2, 3 of a plot when several runs are shown
MAX_SKIP_FRAMES = 15              # read on (instead of jumping in the file) up to this many frames


class SignalPlot:
    """
    One matplotlib axes that shows several signals over time, plus
        - one checkbox in the group title to show / hide the WHOLE plot
        - one checkbox per signal to show / hide this line
    self.ax is None while the plot is hidden.
    """

    def __init__(self, title, ylabel, signal_names, redraw, toggle_plot, shown=True,
                 hidden_signals=()):
        """Create the checkbox variables; the axes is created later by PlotStack.build_axes."""
        self.ax = None                     # set by PlotStack.build_axes
        self.title = title                 # also the title of the checkbox group
        self.ylabel = ylabel               # axis label incl. unit
        self.signal_names = signal_names   # e.g. ("a_x", "a_y", "a_z")
        self.redraw = redraw               # function that redraws the canvas
        self.toggle_plot = toggle_plot     # function called when the plot is shown / hidden
        self.lines = {}                    # signal name -> list of matplotlib lines (one per run)
        # True = the whole plot is shown
        self.shown = tk.BooleanVar(value=shown)
        # One BooleanVar per signal: True = visible. Kept when new data is loaded.
        # Signals in hidden_signals are switched off at the start.
        self.visible = {name: tk.BooleanVar(value=name not in hidden_signals)
                        for name in signal_names}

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

    def draw(self, runs, empty_text, events=()):
        """
        Draw the signals.
            runs         list of (t, signals, run label, colour), one entry per run:
                           t        time axis [s], shape (N,)
                           signals  array of shape (N, number of signals)
                         colour None: one run, every signal in its own colour (Measurement tab)
                         otherwise:   each run in its colour, the signals with different
                                      line styles
            empty_text   text shown when there is no data (runs is empty)
            events       vertical lines: list of (time [s], legend text, colour, line style)
        """
        self.lines = {name: [] for name in self.signal_names}
        ax = self.ax
        if ax is None:          # plot is hidden
            return
        ax.clear()
        # small fonts: at 900 x 600 the three plots are low (see PlotStack.finish for the titles)
        ax.set_ylabel(self.ylabel, fontsize=8)
        ax.tick_params(labelsize=7, pad=1)
        ax.grid(True, alpha=0.3)

        if not runs:
            ax.text(0.5, 0.5, empty_text, transform=ax.transAxes,
                    ha="center", va="center", color="gray")
            return

        for t, signals, run_label, colour in runs:
            for i, name in enumerate(self.signal_names):
                if colour is None:
                    (line,) = ax.plot(t, signals[:, i], label=name)
                else:
                    (line,) = ax.plot(t, signals[:, i], color=colour,
                                      linestyle=LINE_STYLES[i % len(LINE_STYLES)],
                                      label=f"{run_label}: {name}")
                self.lines[name].append(line)
        for event_time, label, color, style in events:
            ax.axvline(event_time, color=color, linestyle=style, linewidth=1.5, label=label)
        self.apply_visibility()

    def apply_visibility(self):
        """Show / hide the lines according to the checkboxes, update legend and y range."""
        if self.ax is None:
            return
        for name, lines in self.lines.items():
            for line in lines:
                line.set_visible(self.visible[name].get())

        # Legend only with the visible, named lines (signals and event lines);
        # matplotlib gives unnamed lines a label starting with "_"
        handles = [h for h in self.ax.get_lines()
                   if h.get_visible() and not h.get_label().startswith("_")]
        if handles:
            # ONE row just above the plot (outside the axes): about one text line high and it
            # never covers the curves; constrained layout keeps the space for it.
            # Centred on the whole figure width (x) right above this plot (y): centred on the
            # axes it would stick out on the right at 900 x 600 (the y label shifts the axes).
            anchor = blended_transform_factory(self.ax.figure.transFigure, self.ax.transAxes)
            self.ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                           bbox_transform=anchor, ncol=len(handles), fontsize=7, framealpha=0.7,
                           borderaxespad=0.2, borderpad=0.2, handlelength=1.0, handletextpad=0.3,
                           columnspacing=0.7)
        elif self.ax.get_legend() is not None:
            self.ax.get_legend().remove()

        self.ax.relim(visible_only=True)
        self.ax.autoscale_view(scalex=False)

    def on_checkbox(self):
        """A signal checkbox was clicked: update the lines and redraw."""
        self.apply_visibility()
        self.redraw()


class PlotCursor:
    """
    Blue vertical line in every plot that shows the current time.
    Fast ("blitting"): after every full redraw the picture of the plots is saved,
    and when the time changes only the line is drawn on top of that picture,
    instead of redrawing all plots.
    Click or drag in a plot -> on_seek(time).
    """

    def __init__(self, canvas, on_seek):
        """Connect the cursor to a FigureCanvasTkAgg; on_seek(t) is called on click / drag."""
        self.canvas = canvas
        self.on_seek = on_seek
        self.lines = []             # one cursor line per axes
        self.axes = ()
        self.time = 0.0
        self.background = None      # saved picture of the plots without the cursor
        self.dragging = False       # True while the left mouse button is held down
        canvas.mpl_connect("draw_event", self._on_draw)
        canvas.mpl_connect("button_press_event", self._on_press)
        canvas.mpl_connect("motion_notify_event", self._on_motion)
        canvas.mpl_connect("button_release_event", self._on_release)

    def set_axes(self, axes):
        """New axes (the figure was drawn again): create the cursor lines again."""
        self.axes = tuple(axes)
        # animated=True: the line is not part of the saved picture, it is drawn on top
        self.lines = [ax.axvline(self.time, color="#1f77b4", linewidth=1.5, zorder=5,
                                 animated=True) for ax in self.axes]
        self.background = None      # old picture is outdated -> wait for the next draw

    def move(self, time_value):
        """Move the cursor lines to time_value [s]."""
        self.time = float(time_value)
        for line in self.lines:
            line.set_xdata([self.time, self.time])
        self._blit()

    def _blit(self):
        """Saved picture + cursor lines on top (or a full redraw if there is no picture yet)."""
        if self.background is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self.background)
        for line in self.lines:
            line.axes.draw_artist(line)
        self.canvas.blit(self.canvas.figure.bbox)

    def _on_draw(self, _event):
        """After every full redraw: save the new picture, then draw the cursor on top."""
        self.background = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
        self._blit()

    def _on_press(self, event):
        """Left click inside a plot: jump to that time and start dragging."""
        if event.button == 1 and event.inaxes in self.axes and event.xdata is not None:
            self.dragging = True
            self.on_seek(event.xdata)

    def _on_motion(self, event):
        """Mouse moved while the button is held: follow the mouse."""
        if self.dragging and event.inaxes in self.axes and event.xdata is not None:
            self.on_seek(event.xdata)

    def _on_release(self, event):
        """Left button released: stop dragging."""
        if event.button == 1:
            self.dragging = False


class PlotStack:
    """
    The plots Camera / Acceleration / Angular velocity below each other on one
    time axis (sharex), with their checkboxes and the time cursor.
    Only the plots that are ticked get an axes.
    """

    def __init__(self, parent, on_layout_changed, on_seek):
        """Create figure, canvas, the three SignalPlots and the cursor inside parent."""
        self.figure = Figure(figsize=(6, 4), dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.on_layout_changed = on_layout_changed   # called after a plot was switched on / off
        redraw = self.canvas.draw_idle
        toggle = self._on_plot_toggled
        # Start view: ALL measured signals (camera x, y; a_x, a_y, a_z; ω_x, ω_y, ω_z).
        # Single signals or whole plots can be switched off with the checkboxes.
        # y labels in two lines: the plots are low when all three are shown (900 x 600)
        self.camera = SignalPlot("Camera", "position\n[m]", ("x", "y"), redraw, toggle)
        self.acc = SignalPlot("Acceleration (IMU)", "acceleration\n[m/s²]",
                              (ACC_FORWARD_NAME, "a_y", "a_z"), redraw, toggle)
        self.gyro = SignalPlot("Angular velocity (IMU)", "angular velocity\n[°/s]",
                               ("ω_x", "ω_y", "ω_z"), redraw, toggle)
        self.plots = (self.camera, self.acc, self.gyro)
        self.axes = ()
        self.cursor = PlotCursor(self.canvas, on_seek)
        self.build_axes()

    def build_checkboxes(self, parent):
        """Row with one checkbox group per plot (inside parent)."""
        row = ttk.Frame(parent)
        for plot in self.plots:
            plot.build_checkboxes(row).pack(side="left", padx=(0, 10))
        return row

    @property
    def widget(self):
        """The Tk widget of the canvas (to pack it into the window)."""
        return self.canvas.get_tk_widget()

    def build_axes(self):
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
        # squeeze=False: always a 2D array, also for a single plot
        axes = self.figure.subplots(len(shown), 1, sharex=True, squeeze=False)[:, 0]
        for plot, ax in zip(shown, axes):
            plot.ax = ax
        self.axes = tuple(axes)

    def _on_plot_toggled(self):
        """A plot was switched on / off: new axes, then the tab draws everything again."""
        self.build_axes()
        self.on_layout_changed()

    def finish(self):
        """After drawing: title and x label in small fonts, cursor lines into the new axes, redraw."""
        # The tab sets its title on the top plot; it becomes the title of the whole figure,
        # so that it does not collide with the legend above the top plot (same text)
        top, bottom = self.axes[0], self.axes[-1]
        title = top.get_title()
        if title:
            top.set_title("")
            self.figure.suptitle(title, fontsize=9)
        bottom.xaxis.label.set_fontsize(8)
        self.cursor.set_axes(self.axes)
        self.canvas.draw_idle()

    def view(self):
        """Shown plots and visible signals, for the PDF (see report.DEFAULT_PLOT_VIEW)."""
        return {key: ([name for name in plot.signal_names if plot.visible[name].get()]
                      if plot.shown.get() else None)
                for key, plot in zip(("camera", "acc", "gyro"), self.plots)}


class VideoPlayer(ttk.Frame):
    """
    Shows the frames of one video file. It has no buttons: a Timeline tells it
    which time to show (show_time). The frames are shown as a picture in a
    Label (much faster than matplotlib), scaled to the area with the same
    aspect ratio.
    """

    def __init__(self, parent, width=400, height=300):
        """Black video area of (at least) width x height pixels with a placeholder text."""
        super().__init__(parent)
        # pack_propagate(False): the area keeps its size, whatever the picture size is.
        self.area = tk.Frame(self, width=width, height=height, bg="black")
        self.area.pack(fill="both", expand=True)
        self.area.pack_propagate(False)
        self.label = tk.Label(self.area, bg="black", fg="gray")
        self.label.place(relx=0.5, rely=0.5, anchor="center")
        self.photo = None          # keep a reference, otherwise Tk deletes the picture
        self.last_frame = None     # last shown frame (BGR), redrawn on resize
        self.capture = None        # cv2.VideoCapture of the open file (None = no video)
        self.t = np.zeros(0)       # time of every frame [s] (clock of the VideoTrack)
        self.current_frame = -1    # shown frame; the file is positioned at current_frame + 1
        self.area.bind("<Configure>", self._on_resize)
        self.show_placeholder("Open a video to play it")

    @property
    def frame_count(self):
        """Number of frames of the open video (0 = no video)."""
        return len(self.t) if self.capture is not None else 0

    def open(self, path, t=None, placeholder="No video file available"):
        """
        Open a video file (path None -> only the placeholder text).
        t = time of every frame, e.g. VideoTrack.t (None: frame number / fps of the file).
        Raises RuntimeError if the file cannot be opened (the old video then stays open).
        """
        new_capture = None
        if path is not None:
            new_capture = cv2.VideoCapture(path)
            if not new_capture.isOpened():
                new_capture.release()
                raise RuntimeError(f"Could not open video for playback: {path}")
        self.close()
        if new_capture is None:
            self.show_placeholder(placeholder)
            return
        self.capture = new_capture
        if t is None:
            fps = new_capture.get(cv2.CAP_PROP_FPS)
            fps = fps if np.isfinite(fps) and fps > 0 else 30.0
            t = np.arange(int(new_capture.get(cv2.CAP_PROP_FRAME_COUNT))) / fps
        self.t = np.asarray(t, dtype=float)
        self.show_frame(0)

    def close(self):
        """Release the video file."""
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.t = np.zeros(0)
        self.current_frame = -1

    def frame_at(self, time_value):
        """Index of the frame closest to time_value (same clock as self.t)."""
        i = int(np.searchsorted(self.t, time_value))
        i = min(max(i, 0), len(self.t) - 1)
        if i > 0 and abs(self.t[i - 1] - time_value) <= abs(self.t[i] - time_value):
            i -= 1
        return i

    def show_time(self, time_value):
        """Show the frame closest to time_value (before / after the video: first / last frame)."""
        if self.frame_count:
            self.show_frame(self.frame_at(time_value))

    def show_frame(self, index):
        """
        Show frame index. A few frames forward (= playing): read on and skip the frames
        in between without decoding them (fast). Otherwise jump in the file (slower).
        """
        if not self.frame_count:
            return
        index = max(0, min(int(index), self.frame_count - 1))
        if index == self.current_frame:
            return
        step = index - self.current_frame
        if self.current_frame >= 0 and 0 < step <= MAX_SKIP_FRAMES:
            for _ in range(step - 1):
                self.capture.grab()
        else:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, frame = self.capture.read()
        self.current_frame = index
        if success:
            self._display_frame(frame)
        else:      # the file has fewer frames than the tracking: keep the last picture
            self.current_frame = -1

    def show_placeholder(self, text):
        """Show a grey text instead of a picture (the next show_frame draws a frame again)."""
        self.last_frame = None
        self.photo = None
        self.current_frame = -1    # otherwise the same frame index would not be drawn again
        self.label.configure(image="", text=text)

    def show_image(self, frame):
        """Show any picture (BGR), e.g. a live camera frame (no video file needed)."""
        self._display_frame(frame)

    def _display_frame(self, frame):
        """Scale the frame (BGR) to the video area, keep the aspect ratio, and show it."""
        self.last_frame = frame
        area_w, area_h = self.area.winfo_width(), self.area.winfo_height()
        frame_h, frame_w = frame.shape[:2]
        if area_w < 10 or area_h < 10:          # window not drawn yet
            area_w, area_h = 400, 300
        scale = min(area_w / frame_w, area_h / frame_h)
        size = (max(1, int(frame_w * scale)), max(1, int(frame_h * scale)))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        image = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(image)
        self.label.configure(image=self.photo, text="")

    def _on_resize(self, _event):
        """The window size changed: scale the last picture to the new size."""
        if self.last_frame is not None:
            self._display_frame(self.last_frame)


class Timeline(ttk.Frame):
    """
    Time slider + Play / Stop + playback speed for a time range [s].
    Calls on_time(t) whenever the time changes (slider, playing, set_time).
    Playing runs in real time (times the speed): the players show the frame that
    belongs to the time, so a slow computer skips frames instead of slowing down.
    With frame_times (time of every video frame on the timeline axis) the buttons
    ◀ / ▶ go exactly one frame back / forward and "Frame: [n]" jumps to frame n.
    """
    TICK_MS = 15                   # while playing, the time is updated every 15 ms
    NO_VIDEO_STEP_S = 1 / 30       # step of ◀ / ▶ when there is no video

    def __init__(self, parent, on_time):
        """Build slider and buttons inside parent; on_time(t) is called on every change."""
        super().__init__(parent)
        self.on_time = on_time
        self.start = self.end = 0.0    # time range of the slider [s]
        self.time = 0.0                # current time [s]
        self.speed = 1.0               # playback speed (1 = real time)
        self.playing = False
        self.after_id = None           # id of the next _tick (to cancel it)
        self.updating = False          # True while the program moves the slider
        self.play_start_wall = 0.0     # wall clock time when Play was pressed [s]
        self.play_start_time = 0.0     # timeline time when Play was pressed [s]
        self.frame_times = None        # time of every video frame on the timeline axis [s]

        # text line above the slider (set by the tab, e.g. "Frame 12 / 300")
        self.text = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.text).pack(fill="x")
        self.scale = ttk.Scale(self, from_=0, to=0, orient="horizontal", command=self._on_scale)
        self.scale.pack(fill="x", pady=(2, 6))
        buttons = ttk.Frame(self)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Play", command=self.play).pack(side="left")
        ttk.Button(buttons, text="Stop", command=self.stop).pack(side="left", padx=(6, 0))
        ttk.Button(buttons, text="◀", width=3,
                   command=lambda: self.step(-1)).pack(side="left", padx=(12, 0))
        ttk.Button(buttons, text="▶", width=3,
                   command=lambda: self.step(+1)).pack(side="left", padx=(2, 0))
        ttk.Label(buttons, text="Frame:").pack(side="left", padx=(12, 2))
        self.frame_entry = ttk.Entry(buttons, width=6)
        self.frame_entry.pack(side="left")
        self.frame_entry.bind("<Return>", self._on_frame_entry)
        ttk.Button(buttons, text="Go", width=4,
                   command=self._on_frame_entry).pack(side="left", padx=(2, 0))
        # Playback speed: 1x = real time, 0.5x = slow motion, 2x = fast
        self.speed_choice = tk.StringVar(value="1x")
        speed_box = ttk.Combobox(buttons, textvariable=self.speed_choice,
                                 values=[f"{s:g}x" for s in PLAYBACK_SPEEDS],
                                 state="readonly", width=6)
        speed_box.pack(side="right")
        speed_box.bind("<<ComboboxSelected>>", self._on_speed_change)
        ttk.Label(buttons, text="Speed:").pack(side="right", padx=(0, 4))
        self.scale.state(["disabled"])    # nothing loaded yet

    def set_range(self, start, end, time_value=None):
        """New time range; go to time_value (None: stay at the current time)."""
        self.stop()
        self.start, self.end = float(start), float(end)
        self.scale.configure(from_=self.start, to=max(self.start, self.end))
        self.scale.state(["!disabled"] if self.end > self.start else ["disabled"])
        self.set_time(self.time if time_value is None else time_value)

    def set_time(self, time_value):
        """Go to a time (kept inside the range) and tell on_time."""
        self.time = float(np.clip(time_value, self.start, self.end))
        # updating = True: moving the slider here must not call _on_scale -> seek -> stop
        self.updating = True
        try:
            self.scale.set(self.time)
        finally:
            self.updating = False
        self.on_time(self.time)

    def step(self, direction):
        """One frame forward (+1) or back (-1); without video a small time step."""
        self.stop()
        frames = self.frame_times
        if frames is None or not len(frames):
            self.set_time(self.time + direction * self.NO_VIDEO_STEP_S)
            return
        # 1e-6: the current frame itself does not count as "next" / "previous"
        if direction > 0:
            later = frames[frames > self.time + 1e-6]
            self.set_time(later[0] if len(later) else self.end)
        else:
            earlier = frames[frames < self.time - 1e-6]
            self.set_time(earlier[-1] if len(earlier) else self.start)

    def current_frame(self):
        """Number (1, 2, ...) of the frame shown at the current time, None without video."""
        frames = self.frame_times
        if frames is None or not len(frames):
            return None
        return int(np.argmin(np.abs(frames - self.time))) + 1

    def _on_frame_entry(self, _event=None):
        """Jump to the frame number typed into the "Frame:" field."""
        frames = self.frame_times
        try:
            number = int(self.frame_entry.get())
        except ValueError:
            return
        if frames is None or not len(frames):
            return
        number = min(max(number, 1), len(frames))
        self.seek(frames[number - 1])    # outside the shown range: kept at its edge

    def seek(self, time_value):
        """Pause and go to a time (used by clicks in the plots and the marker list)."""
        self.stop()
        self.set_time(time_value)

    def _on_scale(self, value):
        """The user moved the slider."""
        if not self.updating:
            self.seek(float(value))

    def play(self):
        """Start or resume playback (at the end: from the start)."""
        if self.playing or self.end <= self.start:
            return
        if self.time >= self.end:
            self.set_time(self.start)
        self.playing = True
        self.play_start_wall = time.perf_counter()
        self.play_start_time = self.time
        self._tick()

    def _tick(self):
        """One playback step: time = start time + elapsed wall clock time * speed."""
        if not self.playing:
            return
        now = self.play_start_time + (time.perf_counter() - self.play_start_wall) * self.speed
        self.set_time(min(now, self.end))
        if now >= self.end:
            self.stop()
            return
        self.after_id = self.after(self.TICK_MS, self._tick)

    def stop(self):
        """Pause playback at the current time."""
        self.playing = False
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None

    def _on_speed_change(self, _event=None):
        """New speed from the list; while playing, continue from the current time."""
        self.speed = float(self.speed_choice.get().rstrip("x"))
        self.play_start_wall = time.perf_counter()
        self.play_start_time = self.time
