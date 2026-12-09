"""
measurement_tab.py - "Measurement" tab: video and the synchronized signals on one time axis, with markers.
"""

import tkinter as tk
from tkinter import messagebox, simpledialog, ttk

import numpy as np

from ..synchronization import movement_time_range
from .data_sources import sync_check_text
from .report import draw_markers, imu_forward_signal
from .widgets import PlotStack, Timeline, VideoPlayer


# =============================================================================
# "Measurement" tab
# =============================================================================
# Explanation of t₀ shown above the plots (text of a Label, shown as it is)
T0_NOTE = (
    "ℹ t₀ (red dashed line) = maximum extension: the rearmost point of the sled, where it "
    "stops moving backward and starts moving forward (velocity = 0).  "
    "How video and IMU are aligned: t₀ is found in the video (rearmost marker position x) "
    "and in the IMU (forward velocity changes from − to +), then refined by matching "
    "the video and IMU velocity before t₀. Both clocks are shifted so that t₀ is the "
    "same moment.  The time axis starts at 0 shortly before the movement, so t₀ is not at 0.")

class MeasurementTab(ttk.Frame):
    """Video player + plots of the loaded measurement on a common time axis, markers."""

    def __init__(self, parent):
        """Build the empty tab inside `parent` (the ttk.Notebook of the main window)."""
        super().__init__(parent)

        # Two columns: left video (40 %), right plots (60 %)
        content = ttk.Frame(self)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=4)
        content.columnconfigure(1, weight=6)
        content.rowconfigure(0, weight=1)

        # The plots start at t = 0 (start of the shown range), NOT at t₀. Conversion
        # between the clocks:
        #   plot time = video.t - video_shift
        #   plot time = t_sync  - sync_shift   (t_sync: synchronized time, t₀ = 0;
        #                                        used for markers and saving)
        self.video_shift = 0.0
        self.sync_shift = 0.0
        self.current_video = None              # VideoTrack that is shown (None = no video)
        self.current_measurement = None        # SynchronizedMeasurement (None = not synchronized)
        self.last_data = (None, None, None)    # (video, imu, measurement) of the last show()

        # ---- video player + time slider / Play / Stop / speed ----------------------
        video_panel = ttk.LabelFrame(content, text="Video", padding=6)
        video_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.player = VideoPlayer(video_panel)
        self.timeline = Timeline(video_panel, on_time=self._on_time)

        # ---- markers (e.g. "1st push"), saved together with the measurement ----
        # Each marker: {"t_sync": time on the synchronized axis [s], "label": text}
        self.markers = []
        self.marker_artists = []          # lines + texts in the plots
        self.on_markers_changed = None    # function called after add / delete
        marker_frame = ttk.LabelFrame(video_panel, text="Markers", padding=4)
        self.marker_list = tk.Listbox(marker_frame, height=4, activestyle="none")
        self.marker_list.pack(side="left", fill="both", expand=True)
        self.marker_list.bind("<<ListboxSelect>>", self._on_marker_select)
        marker_buttons = ttk.Frame(marker_frame)
        marker_buttons.pack(side="left", fill="y", padx=(6, 0))
        ttk.Button(marker_buttons, text="Add marker", command=self.add_marker).pack(fill="x")
        ttk.Button(marker_buttons, text="Delete", command=self.delete_marker).pack(
            fill="x", pady=(4, 0))

        # markers and timeline packed FIRST at the bottom: their buttons always stay
        # visible, the video gets the rest of the height
        marker_frame.pack(side="bottom", fill="x", pady=(8, 0))
        self.timeline.pack(side="bottom", fill="x", pady=(4, 0))
        self.player.pack(fill="both", expand=True)

        # ---- plots: camera position, acceleration, angular velocity (PlotStack) --
        graph_panel = ttk.Frame(content)
        graph_panel.grid(row=0, column=1, sticky="nsew")
        # a plot switched on / off -> draw everything again with the last data
        self.stack = PlotStack(graph_panel, on_layout_changed=lambda: self.show(*self.last_data),
                               on_seek=self.timeline.seek)

        # ---- sync check: do video and IMU fit together? (green / orange / grey) --
        self.sync_label = tk.Label(graph_panel, anchor="w", padx=8, pady=3)
        self.sync_label.pack(fill="x", pady=(6, 0))
        self.set_sync_check(None)

        # ---- what t₀ is and how video and IMU are aligned ------------------------
        t0_label = tk.Label(graph_panel, text=T0_NOTE, fg="#404040", bg="#eef3fa", anchor="w",
                            justify="left", padx=8, pady=4)
        t0_label.pack(fill="x", pady=(4, 0))
        # break the lines at the current width of the panel
        t0_label.bind("<Configure>",
                      lambda event: t0_label.configure(wraplength=max(200, event.width - 20)))

        self.stack.build_checkboxes(graph_panel).pack(fill="x", pady=(6, 0))
        self.stack.widget.pack(fill="both", expand=True)
        self.show(video=None, imu=None, measurement=None)

    def set_sync_check(self, check):
        """Show the result of the sync check (None = not synchronized)."""
        text, colour = sync_check_text(check)
        self.sync_label.configure(text=text, bg=colour)

    def plot_view(self):
        """Shown plots and visible signals, for the PDF (see report.DEFAULT_PLOT_VIEW)."""
        return self.stack.view()

    # -------------------------------------------------------------------------
    # Video
    # -------------------------------------------------------------------------
    def set_video(self, path, video=None):
        """Open a video for playback, or show a placeholder when there is no file.

        video: the VideoTrack of this file; its time axis is used for the frames.
        """
        self.timeline.stop()
        self.player.open(path, t=video.t if video is not None else None)

    def close_video(self):
        """Stop playing and release the video file (when the program is closed)."""
        self.timeline.stop()
        self.player.close()

    def _on_time(self, t_plot):
        """The timeline moved: video frame, cursor in the plots, text above the slider."""
        if self.current_video is not None:
            self.player.show_time(t_plot + self.video_shift)      # plot time -> video clock
        self.stack.cursor.move(t_plot)
        if self.player.frame_count:
            self.timeline.text.set(f"Frame {self.player.current_frame + 1} / "
                                   f"{self.player.frame_count}   (t = {t_plot:.2f} s)")
        elif self.timeline.end > self.timeline.start:
            self.timeline.text.set(f"t = {t_plot:.2f} s   (no video)")
        else:
            self.timeline.text.set("No video loaded")

    # -------------------------------------------------------------------------
    # Plots
    # -------------------------------------------------------------------------
    def show(self, video, imu, measurement):
        """
        Draw the loaded data.
            measurement  SynchronizedMeasurement -> common time axis, sync event marked
            otherwise    the single loaded VideoTrack / ImuData on its own clock
        """
        # same objects as last time (e.g. a plot was only switched on / off)?
        same_data = all(a is b for a, b in zip((video, imu, measurement), self.last_data))
        self.last_data = (video, imu, measurement)
        # ---- plot time: every plot starts at t = 0 ------------------------------
        # synchronized: t = 0 is the start of the movement range where BOTH devices
        #               recorded (movement_time_range); t₀ (t_sync = 0) is only the
        #               reference of the synchronization and is shown as a red line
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

        # ---- event lines ---------------------------------------------------------
        #   red dashed      t₀ = synchronization point (maximum extension, t_sync = 0)
        #   orange dash-dot biggest forward acceleration (IMU)
        # Synchronized: both are on the common time axis -> shown in EVERY plot.
        # Not synchronized: only the IMU events, only in the IMU plots (IMU clock).
        # Each event: (time on the plot axis [s], legend text, colour, line style)
        all_events = []       # shown in every plot
        imu_events = []       # shown only in the IMU plots
        a_forward = None
        if synchronized:
            all_events.append((-self.sync_shift, f"t₀ sync event ({-self.sync_shift:.2f} s)",
                               "red", "--"))
        if imu is not None:
            a_forward, t_peak, t_extension = imu_forward_signal(imu)    # IMU clock
            peak = (t_peak - imu_shift, f"max. acceleration {a_forward.max():.1f} m/s² "
                                        f"({t_peak - imu_shift:.2f} s)", "darkorange", "-.")
            if synchronized:
                all_events.append(peak)
            else:
                imu_events.append(peak)
                if t_extension is not None:
                    imu_events.append((t_extension - imu_shift,
                                       f"max. extension ({t_extension - imu_shift:.2f} s)",
                                       "red", "--"))
        imu_plot_events = all_events + imu_events

        # ---- plot 1: x, y from the video tracking -------------------------------
        # a "run" = (time axis, signals as columns, run label, colour) - see SignalPlot.draw;
        # label and colour are None: SignalPlot.draw does not use them
        camera_runs = ([(t_video, np.column_stack([video.x, video.y]), None, None)]
                       if video is not None else [])
        self.stack.camera.draw(camera_runs, "No video loaded", events=all_events)

        # ---- plot 2: acceleration ------------------------------------------------
        # a_x = forward acceleration with the rest offset removed (imu_forward_signal ->
        # forward_acceleration, the same signal as for the event detection);
        # a_y, a_z filtered as loaded
        acc_runs, gyro_runs = [], []
        if imu is not None:
            acc_runs = [(t_imu, np.column_stack([a_forward, imu.acc[:, 1], imu.acc[:, 2]]),
                         None, None)]
            gyro_runs = [(t_imu, imu.gyro, None, None)]
        self.stack.acc.draw(acc_runs, "No IMU data loaded", events=imu_plot_events)

        # ---- plot 3: ω_x, ω_y, ω_z (filtered IMU data) ---------------------------
        self.stack.gyro.draw(gyro_runs, "No IMU data loaded", events=imu_plot_events)

        # ---- title, time axis label and time range ---------------------------
        top_ax, bottom_ax = self.stack.axes[0], self.stack.axes[-1]
        if synchronized:
            top_ax.set_title("Video and IMU synchronized at t₀ (maximum extension)")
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

        self.marker_artists = []          # ax.clear() has removed the old ones
        self._fill_marker_list()          # sync_shift may have changed
        self._draw_markers()
        self.stack.finish()
        # Play and the slider only cover the shown range (before the start and after the
        # sled has left the picture nothing interesting happens). New data: from its start.
        # frame_times: ◀ / ▶ and "Frame:" of the timeline go exactly to the video frames
        self.timeline.frame_times = t_video if video is not None and self.player.frame_count else None
        self.timeline.set_range(start, end, time_value=None if same_data else start)

    # -------------------------------------------------------------------------
    # Markers
    # -------------------------------------------------------------------------
    def set_markers(self, markers):
        """Replace all markers (e.g. after loading a saved measurement)."""
        self.markers = sorted(markers, key=lambda m: m["t_sync"])
        self._markers_changed(notify=False)

    def add_marker(self):
        """Add a marker at the current time of the slider, the user types the label."""
        if self.current_measurement is None:
            messagebox.showinfo("Add marker", "Markers need a synchronized measurement:\n"
                                              "load a recording with video AND IMU first.")
            return
        self.timeline.stop()
        t_plot = self.timeline.time
        label = simpledialog.askstring(
            "Add marker", f"Label for the marker at t = {t_plot:.2f} s:",
            initialvalue="1st push", parent=self)
        if not label:             # cancelled or empty
            return
        # stored on the synchronized axis (t_sync), so it stays right when the plot range changes
        self.markers.append({"t_sync": round(t_plot + self.sync_shift, 4),
                             "label": label.strip()})
        self.markers.sort(key=lambda m: m["t_sync"])
        self._markers_changed()

    def delete_marker(self):
        """Delete the marker that is selected in the list."""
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
            self.timeline.seek(self.markers[selection[0]]["t_sync"] - self.sync_shift)

    def _fill_marker_list(self):
        """Marker list with the times on the plot axis (not t_sync)."""
        self.marker_list.delete(0, "end")
        for m in self.markers:
            self.marker_list.insert("end", f"{m['t_sync'] - self.sync_shift:.2f} s   {m['label']}")

    def _markers_changed(self, notify=True):
        """Update list and plots; notify=True also calls on_markers_changed (the main
        window then redraws the Analysis tab with the new markers)."""
        self._fill_marker_list()
        self._draw_markers()
        self.stack.canvas.draw_idle()
        if notify and self.on_markers_changed is not None:
            self.on_markers_changed()

    def _draw_markers(self):
        """Purple dotted line per marker in every plot, label in the top plot
        (only for a synchronized measurement: markers are stored in synchronized time)."""
        for artist in self.marker_artists:
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass          # already removed by ax.clear()
        self.marker_artists = []
        if self.current_measurement is None:
            return
        shifted = [{"t_sync": m["t_sync"] - self.sync_shift, "label": m["label"]}
                   for m in self.markers]
        self.marker_artists = draw_markers(self.stack.axes, shifted,
                                           label_ax=self.stack.axes[0])
