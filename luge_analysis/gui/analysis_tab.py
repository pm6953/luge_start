"""
analysis_tab.py - "Analysis" tab: video player, key figures table and velocity plots.
"""

import tkinter as tk
import tkinter.font as tkfont
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .analysis import analyze_start, format_value, key_figure_groups
from .report import draw_analysis
from .widgets import PlotCursor, Timeline, VideoPlayer


# =============================================================================
# "Analysis" tab
# =============================================================================
# Explanation below the key figures table
ANALYSIS_NOTE = ("t₀ = maximum extension (rearmost point of the sled).  Acceleration phase = from t₀ "
                 "until the forward acceleration a_x is below 0 again: the end of the pull as the "
                 "sled feels it (the hands and handles are not measured).  '–' = no data, e.g. the "
                 "marker is not in the picture at that moment.")
# Smallest window size [px] at which video, table (a few rows + scrollbar) and note stay usable
MIN_WINDOW_SIZE = (900, 600)


class AnalysisTab(ttk.Frame):
    """Video player + key figures of the loaded start (analysis.py) + velocity plot (report.py)."""

    def __init__(self, parent):
        """Build the empty tab inside `parent` (the ttk.Notebook of the main window)."""
        super().__init__(parent)
        self.measurement = None        # SynchronizedMeasurement that is shown
        self.video_path = None         # its video file (None = no video)

        self.message = tk.StringVar()
        # start wraplength small, then adapted to the width (like the note below the table)
        message_label = tk.Label(self, textvariable=self.message, fg="#b00000", anchor="w",
                                 justify="left", wraplength=300)
        message_label.pack(fill="x", pady=(6, 0))
        message_label.bind("<Configure>",
                           lambda event: message_label.configure(wraplength=max(200, event.width - 10)))

        # Two columns: left video + table (40 %), right plots (60 %)
        content = ttk.Frame(self)
        content.pack(fill="both", expand=True)
        content.columnconfigure(0, weight=4)
        content.columnconfigure(1, weight=6)
        content.rowconfigure(0, weight=1)

        # Left column: video on top (40 %), table below (60 %); both grow and shrink with the window.
        # uniform: the WHOLE height is split 2 : 3 (without it the weights only share the extra space
        # and the video keeps its requested height)
        left = ttk.Frame(content)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=2, uniform="left")
        left.rowconfigure(1, weight=3, uniform="left")
        self.winfo_toplevel().minsize(*MIN_WINDOW_SIZE)

        # video player: jump to a frame, cursor line in the plots
        video_panel = ttk.LabelFrame(left, text="Video", padding=6)
        video_panel.grid(row=0, column=0, sticky="nsew")
        # timeline packed FIRST at the bottom: its buttons always stay visible,
        # the video gets the rest of the height
        self.timeline = Timeline(video_panel, on_time=self._on_time)
        self.timeline.pack(side="bottom", fill="x", pady=(4, 0))
        self.player = VideoPlayer(video_panel, width=360, height=180)
        self.player.pack(fill="both", expand=True)
        self.player.show_placeholder("Load a recording with video AND IMU")

        # key figures table (grouped)
        # Treeview: "#0" is the tree column (group title / quantity), then 3 value columns
        # Grid: only the table row has a weight, so the note row keeps its height and is never
        # pushed out; if the space is too small, the table shrinks and the scrollbar takes over.
        table_frame = ttk.LabelFrame(left, text="Key figures", padding=6)
        table_frame.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        table_frame.rowconfigure(1, weight=0)
        # height = rows the table asks for at least (Tk default 10 would stop it from shrinking);
        # it grows beyond that through the grid weight
        self.table = ttk.Treeview(table_frame, columns=("value", "unit", "source"),
                                  show="tree headings", height=4)
        for column, text, width in (("#0", "Quantity", 300), ("value", "Value", 140),
                                    ("unit", "Unit", 50), ("source", "Source", 60)):
            self.table.heading(column, text=text, anchor="w")
            self.table.column(column, width=width, anchor="w", stretch=column == "#0")
        # a real named font: the tuple ("TkDefaultFont", 9, "bold") fell back to Arial, which has no ₀
        self.group_font = tkfont.nametofont("TkDefaultFont").copy()
        self.group_font.configure(weight="bold")
        self.table.tag_configure("group", background="#e6e6e6", font=self.group_font)
        self.table.tag_configure("warning", foreground="#b00000")
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        # start wraplength: without it the label asks for the width of the whole text in one line
        # and pushes the plots to the side
        note = tk.Label(table_frame, text=ANALYSIS_NOTE, fg="gray", justify="left", anchor="w",
                        wraplength=300)
        note.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        # break the note into lines at the current width of the panel
        note.bind("<Configure>", lambda event: note.configure(wraplength=max(200, event.width - 10)))

        # plots: velocity, position, acceleration (same drawing as page 3 of report.pdf)
        self.figure = Figure(figsize=(6, 5), dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=content)
        self.canvas.get_tk_widget().grid(row=0, column=1, sticky="nsew")
        # click / drag in a plot -> the timeline jumps there (and moves the video)
        self.cursor = PlotCursor(self.canvas, on_seek=self.timeline.seek)
        self.show(None)

    def show(self, measurement, markers=(), video_path=None):
        """Fill video, table and plots for a SynchronizedMeasurement (None = nothing to analyse).

        markers     the markers of the Measurement tab (drawn as purple lines)
        video_path  video file of the measurement (None = only the plots)
        """
        self.table.delete(*self.table.get_children())
        self.figure.clear()
        self.cursor.set_axes(())
        # Only a new measurement / video file reopens the video (not a changed marker)
        new_data = measurement is not self.measurement or video_path != self.video_path
        result = None
        if measurement is None:
            self.message.set("The analysis needs a synchronized measurement: "
                             "load a recording with video AND IMU.")
        else:
            try:
                result = analyze_start(measurement)
            except Exception as error:
                self.message.set(f"Analysis not possible: {error}")

        if result is not None:
            self.message.set("Warning: the video tracking jumps (marker mixed up?) - the video "
                             "values may be wrong." if result.tracking_jumps else "")
            for title, rows in key_figure_groups(result):
                tags = ("group", "warning") if title.startswith("WARNING") else ("group",)
                group = self.table.insert("", "end", text=title, open=True, tags=tags)
                for quantity, value, unit, source in rows:
                    self.table.insert(group, "end", text=quantity,
                                      values=(format_value(value, unit, quantity), unit, source))
            axes = self.figure.subplots(3, 1, sharex=True,
                                        gridspec_kw={"height_ratios": [2.2, 1, 1]})
            draw_analysis(*axes, result, markers)
            self.cursor.set_axes(axes)
        self.canvas.draw_idle()

        # video (opened again only when the measurement or the file changed)
        if new_data:
            self.measurement, self.video_path = measurement, video_path
            self.timeline.stop()
            try:
                self.player.open(video_path if measurement is not None else None,
                                 t=measurement.video.t if measurement is not None else None,
                                 placeholder="No video file - only the plots"
                                 if measurement is not None else
                                 "Load a recording with video AND IMU")
            except RuntimeError:
                self.player.show_placeholder("Video could not be opened - only the plots")

        # timeline: the time range of the plots, synchronized time (t₀ = 0)
        if result is None:
            self.timeline.frame_times = None
            self.timeline.set_range(0.0, 0.0, time_value=0.0)
            return
        start, end = self.cursor.axes[-1].get_xlim()
        # frame times on the synchronized axis: ◀ / ▶ and "Frame:" go exactly to video frames
        self.timeline.frame_times = measurement.video_t_sync if self.player.frame_count else None
        # new measurement: start at t₀; markers changed: stay where you are
        self.timeline.set_range(start, end, time_value=0.0 if new_data else None)

    def _on_time(self, t_sync):
        """The timeline moved: video frame, cursor in the plots, text above the slider."""
        m = self.measurement
        if m is not None:
            self.player.show_time(t_sync + m.t_video_event)      # video clock
        self.cursor.move(t_sync)
        frame = self.timeline.current_frame()
        if frame is not None:
            self.timeline.text.set(f"Frame {frame} / {self.player.frame_count}   "
                                   f"(t = {t_sync:+.2f} s relative to t₀)")
        elif m is not None:
            self.timeline.text.set(f"t = {t_sync:+.2f} s relative to t₀   (no video)")
        else:
            self.timeline.text.set("")

    def close_video(self):
        """Stop playing and release the video file (when the program is closed)."""
        self.timeline.stop()
        self.player.close()
