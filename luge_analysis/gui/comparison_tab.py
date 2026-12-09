"""
comparison_tab.py - "Comparison" tab: two runs side by side (videos, overlay plots, key figures table).
"""

import os
import queue
import threading
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import dataclass
from datetime import datetime
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .. import config
from . import storage
from .analysis import (MAX_ACC_QUANTITY, PLOT_RANGE_S, analyze_start, format_value,
                       key_figure_groups)
from .analysis_tab import MIN_WINDOW_SIZE
from .data_sources import (check_measurement, find_recordings, load_imu, load_video,
                           recording_label, synchronize_measurement)
from .report import draw_comparison
from .widgets import PlotCursor, Timeline, VideoPlayer


# =============================================================================
# "Comparison" tab
# =============================================================================
TK_COLOURS = {"A": "#1f77b4", "B": "#ff7f0e"}      # report.RUN_COLOURS for the Tk widgets
# Prefixes in the run lists: where the run comes from
SAVED, CURRENT, RECORDING = "[saved]", "[current]", "[recording]"
COMPUTING = "computing…"
NOT_ADDED = "comparison not added: "       # start of every reason why the PDF has no comparison page
# Explanation below the table (one line, so that the table keeps its rows at 900 x 600)
COMPARISON_NOTE = ("Both runs are aligned at t₀. Small differences can lie within the measurement "
                   "error.  Difference = B − A.  '–' = no data.")
POLL_MS = 100           # how often the main thread looks for results of the worker thread [ms]
# Row weights videos : plot : table at the smallest window (MIN_WINDOW_SIZE): the table then
# shows its group row + 3 rows and the plot its labels and legend
BASE_ROW_WEIGHTS = (30, 30, 40)
SMALL_CONTENT_HEIGHT = 430   # height of the rows at MIN_WINDOW_SIZE [px]; above it the videos grow


@dataclass
class Run:
    """One run that can be shown: key figures, sync check and what the videos need."""
    result: object = None        # StartAnalysis (None = could not be loaded, see error)
    check: dict = None           # sync check (see run_sync_check), None = not available
    error: str = None            # short readable text if the run could not be loaded
    measurement: object = None   # SynchronizedMeasurement (video clock -> t_sync)
    video_path: str = None       # video file of the run (None = no video)


class _Cancelled(Exception):
    """Raised inside the progress callback when the result of the worker is no longer needed."""


def _is_number(value):
    """True for a finite number (False for None and NaN)."""
    return value is not None and np.isfinite(value)


def _sync_line(check):
    """One line with the sync check below a run list ("sync check: –" if not available).

    Same numbers as report.sync_check_line, in lower case and without the "could not be
    computed" text.
    """
    if not check or not (_is_number(check.get("correlation")) and _is_number(check.get("lag"))):
        return "sync check: –"
    return f"sync check: correlation {check['correlation']:.2f}, best shift {check['lag']:+.2f} s"


def comparison_rows(results, sources, pending_keys=()):
    """Rows of the comparison table (the table in the tab AND the PDF page use them).

    results       {"A" / "B": StartAnalysis} of the runs that are shown
    sources       {"IMU", "video"}: only key figures from sources that both runs have
    pending_keys  runs still computing: their cells show 'computing…'
    Returns [(group title, [(quantity [unit], text A, text B, text difference, main row?), ...]), ...]
    The warning group (tracking jumps) is left out: it is shown in the message line.
    """
    groups = {}                    # {group title: {quantity: unit}} in the order of key_figure_groups
    values = {}                    # "A" / "B" -> {quantity: value}
    for key, result in results.items():
        values[key] = {}
        for title, rows in key_figure_groups(result):
            if title.startswith("WARNING"):
                continue
            for quantity, value, unit, source in rows:
                values[key][quantity] = value
                if source in sources:
                    groups.setdefault(title, {})[quantity] = unit

    def cell(key, quantity, unit):
        """Text of one value cell."""
        if key in pending_keys:
            return COMPUTING
        return format_value(values.get(key, {}).get(quantity), unit, quantity)

    table = []
    for title, rows in groups.items():
        lines = []
        for quantity, unit in rows.items():
            a = values.get("A", {}).get(quantity)
            b = values.get("B", {}).get(quantity)
            if _is_number(a) and _is_number(b):
                difference = format_value(b - a, unit, quantity)
                if b - a > 0:
                    difference = "+" + difference
            else:
                difference = "–"
            lines.append((f"{quantity}  [{unit}]", cell("A", quantity, unit),
                          cell("B", quantity, unit), difference, quantity == MAX_ACC_QUANTITY))
        table.append((title, lines))
    return table


def _compute_recording(name, files, results, cancel):
    """Worker thread: the pipeline of the Measurement tab for one raw recording.

    files    {"video": path or None, "imu": path or None}   (see find_recordings)
    results  queue.Queue; gets ("progress", frame, n_frames) and at the end ("done", Run)
    cancel   threading.Event: when it is set, the tracking stops and nothing is returned
    Never touches a Tk widget: only the main thread may do that.
    """
    def progress(frame, n_frames):
        """Called by the tracking for every frame."""
        if cancel.is_set():
            raise _Cancelled()
        if frame % 10 == 0:
            results.put(("progress", frame, n_frames))

    file = name
    try:
        if files["video"] is None:
            raise ValueError(f"no video file (data/video/{name}.mp4)")
        if files["imu"] is None:
            raise ValueError(f"no IMU file (data/imu/{name}.csv)")
        file = os.path.basename(files["video"])
        video = load_video(files["video"], progress_callback=progress)
        file = os.path.basename(files["imu"])
        imu = load_imu(files["imu"])
        file = f"{name} (video + IMU)"
        measurement, _, check = synchronize_measurement(video, imu)
        results.put(("done", Run(analyze_start(measurement), check, None, measurement,
                                 files["video"])))
    except _Cancelled:
        pass                     # nobody waits for this result any more
    except Exception as error:
        results.put(("done", Run(error=f"{file}: {error}")))


class ComparisonTab(ttk.Frame):
    """Two runs (saved, currently loaded or raw recording): videos, a_x and velocity plots,
    one table."""

    def __init__(self, parent, get_current=None):
        """Build the tab inside `parent` (the ttk.Notebook of the main window).

        get_current  function -> (SynchronizedMeasurement or None, sync check, name, video path)
                     of the measurement loaded in the Measurement tab (None = no [current] entry)
        """
        super().__init__(parent)
        self.get_current = get_current
        self.sources = {}     # label in the lists -> (SAVED, folder) / (RECORDING, (name, files)) / (CURRENT, None)
        self.loaded = {}      # (kind, folder or name) -> Run
        self.current = None   # Run of [current]: analysed again only if the measurement changed
        # Each side is independent: choosing in the list only selects, "Load" loads (load_run)
        #   side[key]  {"label": loaded label or None, "run": its Run (None while computing)}
        #   jobs[key]  running worker of this side {"name", "label", "queue", "cancel"} or None
        self.side = {key: {"label": None, "run": None} for key in ("A", "B")}
        self.jobs = {"A": None, "B": None}
        self.poll_ids = {"A": None, "B": None}     # after() ids of _poll_job (cancelled on close)
        self.shown = {}       # "A" / "B" -> Run that is shown at the moment (only loaded runs)
        self.opened = {"A": None, "B": None}   # what each video player shows (to reopen only on change)
        self.base_messages = []                # messages of update_view
        # a real named font (see AnalysisTab: the tuple fell back to Arial, which has no ₀)
        self.group_font = tkfont.nametofont("TkDefaultFont").copy()
        self.group_font.configure(weight="bold")

        # ---- choice of the two runs, each with its sync check below -------------
        choice_row = ttk.Frame(self)
        choice_row.pack(fill="x", pady=(6, 0))
        choice_row.columnconfigure(0, weight=1, uniform="runs")
        choice_row.columnconfigure(1, weight=1, uniform="runs")
        self.choice, self.boxes, self.sync_text, self.sync_warning = {}, {}, {}, {}
        self.load_buttons, self.load_hint = {}, {}
        for column, key in enumerate(("A", "B")):
            # row 0: label, list, Load, sync warning;  row 1: sync check line, load hint
            cell = ttk.Frame(choice_row)
            cell.grid(row=0, column=column, sticky="ew", padx=(0, 12))
            cell.columnconfigure(1, weight=1)
            tk.Label(cell, text=f"Run {key}:", fg=TK_COLOURS[key],
                     font=self.group_font).grid(row=0, column=0, padx=(0, 4))
            self.choice[key] = tk.StringVar()
            # width small: the list may shrink at 900 x 600, the grid weight lets it grow
            # postcommand: [current] shows the name of the measurement loaded right now
            box = ttk.Combobox(cell, textvariable=self.choice[key], state="readonly", width=22,
                               postcommand=self._update_current_label)
            box.grid(row=0, column=1, sticky="ew")
            # choosing only SELECTS a run (hint "not loaded"); loading starts with "Load"
            box.bind("<<ComboboxSelected>>", lambda event: self._update_hints())
            self.boxes[key] = box
            # stays enabled while this side computes: Load then stops it and loads the new run
            self.load_buttons[key] = ttk.Button(cell, text="Load", width=6,
                                                command=lambda key=key: self.load_run(key))
            self.load_buttons[key].grid(row=0, column=2, padx=(4, 0))
            self.sync_warning[key] = tk.StringVar()
            tk.Label(cell, textvariable=self.sync_warning[key], fg="#b00000").grid(row=0, column=3,
                                                                                   padx=(4, 0))
            self.sync_text[key] = tk.StringVar()
            sync_label = tk.Label(cell, textvariable=self.sync_text[key], fg="gray", anchor="w",
                                  justify="left", wraplength=200)
            sync_label.grid(row=1, column=0, columnspan=2, sticky="ew")
            sync_label.bind("<Configure>", lambda event, label=sync_label:
                            label.configure(wraplength=max(150, event.width - 10)))
            self.load_hint[key] = tk.StringVar()
            tk.Label(cell, textvariable=self.load_hint[key], fg="#c06000").grid(
                row=1, column=2, columnspan=2, sticky="e")
        self.refresh_button = tk.Button(choice_row, text="Refresh", command=self.refresh_runs)
        self.refresh_button.grid(row=0, column=2, sticky="n")

        # message line: only packed while it has a text (saves a line at 900 x 600)
        self.message = tk.StringVar()
        self.message_label = tk.Label(self, textvariable=self.message, fg="#b00000", anchor="w",
                                      justify="left", wraplength=300)
        self.message_label.bind("<Configure>", lambda event: self.message_label.configure(
            wraplength=max(200, event.width - 10)))

        # Rows: videos, timeline (own height), plot, table; all grow and shrink with the window.
        # uniform: the WHOLE height is split by the weights (see AnalysisTab). The weights
        # depend on the height (_set_row_weights): small window -> enough table rows,
        # big window -> the extra height goes mainly to the videos.
        self.content = ttk.Frame(self)
        self.content.pack(fill="both", expand=True, pady=(4, 0))
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(1, weight=0)
        self._set_row_weights(SMALL_CONTENT_HEIGHT)
        self.content.bind("<Configure>", lambda event: self._set_row_weights(event.height))
        self.winfo_toplevel().minsize(*MIN_WINDOW_SIZE)

        # ---- two video panels side by side, in the colours of the runs --------------
        videos = ttk.Frame(self.content)
        videos.grid(row=0, column=0, sticky="nsew")
        videos.rowconfigure(0, weight=1)
        self.video_panels, self.players = {}, {}
        for column, key in enumerate(("A", "B")):
            videos.columnconfigure(column, weight=1, uniform="videos")
            panel = tk.LabelFrame(videos, text=f"{key}: –", fg=TK_COLOURS[key], font=self.group_font,
                                  highlightbackground=TK_COLOURS[key], highlightthickness=2, bd=0)
            panel.grid(row=0, column=column, sticky="nsew", padx=(0, 4) if key == "A" else (4, 0))
            # small requested size: the grid weights decide the size, not the video
            self.players[key] = VideoPlayer(panel, width=160, height=90)
            self.players[key].pack(fill="both", expand=True, padx=2, pady=2)
            self.video_panels[key] = panel

        # ---- shared playback: one slider / Play / speed for both videos and the cursor ----
        self.timeline = Timeline(self.content, on_time=self._on_time)
        self.timeline.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        # "Frame: [n] Go" means a frame of ONE video: with two videos it has no meaning here.
        # Hidden only in this tab (the Measurement tab keeps it); ◀ / ▶ stay (see _open_videos)
        for widget in self.timeline.frame_entry.master.winfo_children():
            if widget is self.timeline.frame_entry or str(widget.cget("text")) in ("Frame:", "Go"):
                widget.pack_forget()

        # ---- one figure: a_x and IMU velocity plots side by side, both runs in each ----------
        self.figure = Figure(figsize=(6, 2), dpi=100, layout="constrained")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.content)
        self.canvas.get_tk_widget().grid(row=2, column=0, sticky="nsew", pady=(4, 0))
        # click / drag in a plot -> the timeline jumps there (as in the Analysis tab)
        self.cursor = PlotCursor(self.canvas, on_seek=self.timeline.seek)

        # ---- key figures table: "#0" = group title / quantity, then 3 value columns ----
        # Grid: only the table row has a weight, so the note keeps its height (see AnalysisTab)
        table_frame = ttk.Frame(self.content)
        table_frame.grid(row=3, column=0, sticky="nsew", pady=(4, 0))
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        table_frame.rowconfigure(1, weight=0)
        # height = rows the table asks for at least; it grows beyond that through the grid weight
        self.table = ttk.Treeview(table_frame, columns=("a", "b", "difference"),
                                  show="tree headings", height=3)
        for column, text, width in (("#0", "Quantity", 340), ("a", "Run A", 150),
                                    ("b", "Run B", 150), ("difference", "Difference (B − A)", 150)):
            self.table.heading(column, text=text, anchor="w")
            self.table.column(column, width=width, anchor="w", stretch=column == "#0")
        self.table.tag_configure("group", background="#e6e6e6", font=self.group_font)
        self.table.tag_configure("main", background="#fff2b3", font=self.group_font)
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        # note and the PDF checkbox in one line (no extra height for the checkbox)
        bottom = ttk.Frame(table_frame)
        bottom.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        # "Save measurement" adds the shown comparison as last page of report.pdf (see
        # comparison_for_report); remembered only while the program runs
        self.add_to_pdf = tk.BooleanVar(value=True)
        ttk.Checkbutton(bottom, text="Add comparison to the PDF when saving",
                        variable=self.add_to_pdf).pack(side="right", padx=(8, 0))
        note = tk.Label(bottom, text=COMPARISON_NOTE, fg="gray", justify="left", anchor="w",
                        wraplength=300)
        note.pack(side="left", fill="x", expand=True)
        note.bind("<Configure>", lambda event: note.configure(wraplength=max(150, event.width - 10)))

        # the tab is shown again: [current] may be another measurement by now (only renamed in
        # the lists; a side that SHOWS [current] is updated, nothing else is loaded)
        self.bind("<Map>", lambda event: self.update_view()
                  if any(self._kind(self.side[key]["label"]) == CURRENT for key in ("A", "B"))
                  else (self._update_current_label(), self._update_hints()))
        self.view = None      # what is shown: {"runs", "sources"} (see update_view)
        self.refresh_runs()

    def _set_row_weights(self, height):
        """Weights of the rows videos / plot / table for the current height of the rows [px].

        At SMALL_CONTENT_HEIGHT: BASE_ROW_WEIGHTS. Every extra pixel goes mostly to the
        videos (their weight grows), the table and the plot only grow a little.
        """
        videos, plot, table = BASE_ROW_WEIGHTS
        extra = max(0.0, height / SMALL_CONTENT_HEIGHT - 1.0)      # 0 at the smallest window
        videos = int(round(videos * (1 + 2.0 * extra)))
        for row, weight in ((0, videos), (2, plot), (3, table)):
            self.content.rowconfigure(row, weight=weight, uniform="comparison")

    # -------------------------------------------------------------------------
    # The runs in the lists
    # -------------------------------------------------------------------------
    def _current_label(self):
        """Label of [current] in the lists: the name of the measurement of the Measurement tab."""
        measurement, _, name, _ = self.get_current()
        return f"{CURRENT} {name}" if measurement is not None else f"{CURRENT} (nothing loaded)"

    def _kind(self, label):
        """SAVED / CURRENT / RECORDING of a label in the lists (None if it is not in them)."""
        return self.sources[label][0] if label in self.sources else None

    def _scan_sources(self):
        """Fill self.sources from the Measurement tab, results/ and the data folders.

        Returns the labels of the saved runs, newest first.
        """
        self.sources = {}
        if self.get_current is not None:
            self.sources[self._current_label()] = (CURRENT, None)
        saved = []
        for folder in storage.find_saved_measurements(config.SAVED_FOLDER):
            saved.append(f"{SAVED} {os.path.basename(folder)}")
            self.sources[saved[-1]] = (SAVED, folder)
        for name, files in find_recordings().items():
            self.sources[f"{RECORDING} {recording_label(name, files)}"] = (RECORDING, (name, files))
        for box in self.boxes.values():
            box["values"] = list(self.sources)
        return saved

    def refresh_runs(self):
        """Look into results/ and the data folders again; the cache of computed runs is cleared.

        Selections stay where the entries still exist; the loaded runs stay shown. Nothing is
        loaded here: only "Load" loads.
        """
        old_current = self._label_of(CURRENT)
        saved = self._scan_sources()
        self._rename_current(old_current)
        self.loaded = {}
        self.current = None
        self.opened = {"A": None, "B": None}   # a saved run may have been saved again
        # default selection (not loaded): the two newest saved runs
        for key, default in (("A", 0), ("B", 1)):
            if self.choice[key].get() not in self.sources:
                self.choice[key].set(saved[min(default, len(saved) - 1)] if saved else "")
        self.update_view()

    def refresh_lists(self):
        """New runs into the lists (e.g. after "Save measurement"); selections and loaded runs
        and the computed runs are kept."""
        old_current = self._label_of(CURRENT)
        self._scan_sources()
        self._rename_current(old_current)
        for key in ("A", "B"):
            if self.choice[key].get() not in self.sources:
                self.choice[key].set("")
        self.update_view()

    def _label_of(self, kind):
        """First label of this kind in the lists (e.g. the [current] entry), None if there is none."""
        return next((label for label, (k, _) in self.sources.items() if k == kind), None)

    def _rename_current(self, old):
        """[current] got a new name (another measurement loaded): rename it in the selections
        and on the sides that show it."""
        new = self._label_of(CURRENT)
        if old is None or new is None or old == new:
            return
        for key in ("A", "B"):
            if self.choice[key].get() == old:
                self.choice[key].set(new)
            if self.side[key]["label"] == old:
                self.side[key]["label"] = new

    def _update_current_label(self):
        """[current] shows the name of the loaded measurement: rename it if that changed."""
        if self.get_current is None:
            return
        old = self._label_of(CURRENT)
        new = self._current_label()
        if old == new:
            return
        self.sources = {(new if label == old else label): source
                        for label, source in self.sources.items()}
        for key in ("A", "B"):
            self.boxes[key]["values"] = list(self.sources)
        self._rename_current(old)

    def load_run(self, key):
        """ "Load" of side key ("A" / "B"): show the run selected in its list.

        [saved] / [current] / an already computed [recording] are shown at once; a new
        [recording] is computed in a worker thread ("computing…" meanwhile). A computation that
        is still running for THIS side is stopped first; the other side is never touched.
        """
        label = self.choice[key].get()
        if label not in self.sources:
            return
        job = self.jobs[key]
        if job is not None and job["label"] == label:
            return                       # this run is already being computed for this side
        self._cancel_job(key)
        self.side[key]["label"] = label
        if self._is_pending(label):
            self.side[key]["run"] = None
            self._start_job(key, label)
        else:
            self.side[key]["run"] = self._load(label)
        self.update_view()

    def _update_hints(self):
        """Hint next to each list: is the selected run the one that is shown?"""
        for key in ("A", "B"):
            chosen, loaded = self.choice[key].get(), self.side[key]["label"]
            if loaded is None:
                self.load_hint[key].set("press Load" if chosen else "")
            elif chosen and chosen != loaded:
                self.load_hint[key].set("not loaded - press Load")
            else:
                self.load_hint[key].set("")

    def _cache_key(self, label):
        """Key of a run in self.loaded: (kind, folder) or (kind, recording name)."""
        kind, source = self.sources[label]
        return kind, source[0] if kind == RECORDING else source

    def _is_pending(self, label):
        """True for a [recording] that is not computed yet."""
        return (label in self.sources and self.sources[label][0] == RECORDING
                and self._cache_key(label) not in self.loaded)

    def _load(self, label):
        """Run of a [saved] or [current] entry (fast), or of an already computed [recording]."""
        kind, source = self.sources[label]
        if kind == CURRENT:
            measurement, check, _, video_path = self.get_current()
            if measurement is None:
                return Run(error="nothing synchronized in the Measurement tab - load a "
                                 "recording with video AND IMU first")
            # the same object as in the Measurement tab; analysed again only if it changed
            if self.current is None or self.current.measurement is not measurement:
                self.current = Run(analyze_start(measurement), check, None, measurement, video_path)
            return self.current
        key = self._cache_key(label)
        if key not in self.loaded and kind == SAVED:
            try:
                measurement, video_path, _, _ = storage.load_measurement(source)
                # run the sync check again, like the main window does for a saved measurement
                self.loaded[key] = Run(analyze_start(measurement), check_measurement(measurement),
                                       None, measurement, video_path)
            except Exception as error:
                text = str(error)
                if os.path.basename(source) not in text:
                    text = f"{os.path.basename(source)}: {text}"
                self.loaded[key] = Run(error=text)
        return self.loaded[key]

    # -------------------------------------------------------------------------
    # Worker thread for [recording] (the video tracking takes several seconds)
    # -------------------------------------------------------------------------
    def _start_job(self, key, label):
        """Compute one raw recording for side key in a worker thread; _poll_job takes the result."""
        name, files = self.sources[label][1]
        job = {"name": name, "label": label, "queue": queue.Queue(), "cancel": threading.Event()}
        self.jobs[key] = job
        threading.Thread(target=_compute_recording,
                         args=(name, files, job["queue"], job["cancel"]), daemon=True).start()
        self.poll_ids[key] = self.after(POLL_MS, self._poll_job, key, job)

    def _cancel_job(self, key):
        """The computation of side key is not needed any more: stop it, its result is ignored."""
        if self.jobs[key] is not None:
            self.jobs[key]["cancel"].set()
            self.jobs[key] = None
        if self.poll_ids[key] is not None:
            self.after_cancel(self.poll_ids[key])
            self.poll_ids[key] = None

    def _poll_job(self, key, job):
        """Main thread: take progress and result of the worker thread of side key."""
        self.poll_ids[key] = None
        if job is not self.jobs[key]:    # cancelled meanwhile: ignore whatever it sends
            return
        while True:
            try:
                item = job["queue"].get_nowait()
            except queue.Empty:
                break
            if item[0] == "progress":
                # shown in the video panel of this side (not in the message line: no table row lost)
                self.players[key].show_placeholder(
                    f"{COMPUTING}\nvideo tracking: frame {item[1]} / {item[2]}")
            else:                        # "done": keep the result (cache), then show it
                self.loaded[(RECORDING, job["name"])] = item[1]
                self.jobs[key] = None
                if self.side[key]["label"] == job["label"]:
                    self.side[key]["run"] = item[1]
                self.update_view()
                return
        self.poll_ids[key] = self.after(POLL_MS, self._poll_job, key, job)

    def close(self):
        """Stop playback and computations, release the video files (when the program is closed)."""
        self.timeline.stop()
        for key in ("A", "B"):
            self._cancel_job(key)
        for player in self.players.values():
            player.close()

    # -------------------------------------------------------------------------
    # Comparison page of the PDF ("Save measurement" in the main window)
    # -------------------------------------------------------------------------
    def comparison_for_report(self):
        """
        Data for the comparison page of report.pdf, built from what this tab shows (nothing is
        computed again). The checkbox decides: when it is on, the two LOADED runs are added,
        whatever they are ([saved], [current], [recording]) and whichever measurement is saved.
        Returns (comparison or None, message or None):
            None, text     no page; text says why (checkbox off, or a run not loaded, still
                           computing or failed: then there is nothing to compare)
            dict, None     the page (see report._comparison_page)
        The text is shown in the message line, the status line and the "saved" dialog.
        """
        if not self.add_to_pdf.get():
            return None, NOT_ADDED + "the checkbox 'Add comparison to the PDF when saving' is off"
        self.update_view()            # [current] may be another measurement by now
        view = self.view
        for key in ("A", "B"):        # both runs must be LOADED (choosing in the list is not enough)
            if self.side[key]["label"] is None:
                return None, NOT_ADDED + f"Run {key} is not loaded (choose a run and press Load)"
            if self.jobs[key] is not None:
                return None, NOT_ADDED + f"Run {key} is still computing"
            if view is None or key not in view["runs"]:
                return None, NOT_ADDED + f"Run {key} could not be loaded"
        runs = view["runs"]
        return {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "names": {key: name for key, (name, _) in runs.items()},
            "results": {key: run.result for key, (_, run) in runs.items()},
            "checks": {key: run.check for key, (_, run) in runs.items()},
            "rows": comparison_rows({key: run.result for key, (_, run) in runs.items()},
                                    view["sources"]),
            "note": COMPARISON_NOTE,
        }, None

    def show_note(self, text):
        """Show an extra line in the message line (e.g. why the comparison is not in the PDF)."""
        self.base_messages = self.base_messages + [text]
        self._show_message()

    # -------------------------------------------------------------------------
    # Plot, table and videos
    # -------------------------------------------------------------------------
    def _show_message(self):
        """Message line with the messages of update_view (hidden if empty)."""
        text = "\n".join(self.base_messages)
        self.message.set(text)
        if text and not self.message_label.winfo_manager():
            self.message_label.pack(fill="x", pady=(4, 0), before=self.content)
        elif not text:
            self.message_label.pack_forget()

    def update_view(self):
        """Show the LOADED run of each side (see load_run); a side that computes shows 'computing…'.

        Nothing is loaded or computed here: a run that is only selected in a list is not shown.
        """
        self._update_current_label()
        loaded = {key: self.side[key]["label"] for key in ("A", "B")}
        self.refresh_button.configure(
            state="disabled" if any(job is not None for job in self.jobs.values()) else "normal")

        messages = []
        n_runs = sum(kind != CURRENT for kind, _ in self.sources.values())
        if n_runs < 2:
            messages.append(f"Only {n_runs} run(s) available - save measurements "
                            "or put recordings into data/ to compare them.")
        runs = {}                      # "A" / "B" -> (name for legend / caption, Run)
        pending_keys = set()
        for key, label in loaded.items():
            self.sync_warning[key].set("")
            if label is None:
                self.sync_text[key].set("")
                continue
            if self.jobs[key] is not None:
                pending_keys.add(key)
                self.sync_text[key].set(f"sync check: {COMPUTING}")
                continue
            if self._kind(label) == CURRENT:
                # a loaded [current] follows the measurement of the Measurement tab
                self.side[key]["run"] = self._load(label)
            run = self.side[key]["run"]
            if run is None:
                continue
            self.sync_text[key].set(_sync_line(run.check))
            if run.check and run.check.get("warning"):
                self.sync_warning[key].set("! check synchronisation")
            if run.result is None:
                messages.append(f"Run {key} could not be loaded - {run.error}")
                continue
            runs[key] = (label, run)     # legend and video caption: the name in the list
        if loaded["A"] and loaded["A"] == loaded["B"]:
            messages.append("Hint: the same run is loaded as Run A and Run B (all differences are 0).")
        self._update_hints()

        # what both runs have: IMU (acceleration) and / or video (position)
        sources = {"IMU", "video"}
        for key, (_, run) in runs.items():
            r = run.result
            has = {"IMU": np.isfinite(r.a_forward).any(), "video": np.isfinite(r.x_video).any()}
            for source, available in has.items():
                if not available:
                    sources.discard(source)
                    messages.append(f"Run {key} has no {source} data - its {source} key figures "
                                    "are not compared.")
            if r.tracking_jumps:
                messages.append(f"Run {key}: the video tracking jumps (marker mixed up?) - "
                                "the video values may be wrong.")
        self.base_messages = messages
        self._show_message()

        self.shown = {key: run for key, (_, run) in runs.items()}
        # kept for the PDF page (comparison_for_report): exactly what is shown
        self.view = {"runs": runs, "sources": sources}
        self._fill_table(runs, sources, pending_keys)
        self._draw_plots(runs if "IMU" in sources else {})
        self._open_videos(loaded, runs, pending_keys)

    def _fill_table(self, runs, sources, pending_keys):
        """One row per key figure: Run A | Run B | Difference (B - A); 'computing…' while pending."""
        self.table.delete(*self.table.get_children())
        results = {key: run.result for key, (_, run) in runs.items()}
        for title, rows in comparison_rows(results, sources, pending_keys):
            group = self.table.insert("", "end", text=title, open=True, tags=("group",))
            for quantity, a, b, difference, main in rows:
                self.table.insert(group, "end", text=quantity, values=(a, b, difference),
                                  tags=("main",) if main else ())

    def _draw_plots(self, runs):
        """a_x and IMU velocity of both runs over t_sync, max a_x (key figure) marked, cursor line."""
        self.figure.clear()
        self.cursor.set_axes(())
        if not runs:
            self.canvas.draw_idle()
            return
        # side by side (one shared x label): stacked plots would need more height
        ax_acc, ax_vel = self.figure.subplots(1, 2, sharex=True,
                                              gridspec_kw={"width_ratios": [1, 1]})
        # the same drawing as on the comparison page of the PDF (report.draw_comparison)
        draw_comparison(ax_acc, ax_vel, {key: (name, run.result) for key, (name, run) in runs.items()})
        self.figure.supxlabel("synchronized time [s]", fontsize=8)
        self.cursor.set_axes((ax_acc, ax_vel))
        self.canvas.draw_idle()

    def _open_videos(self, loaded, runs, pending_keys):
        """Open the video of each loaded run (only if it changed), then the common time range at t₀."""
        changed = False
        for key in ("A", "B"):
            player = self.players[key]
            name, run = runs.get(key, (loaded[key] or "–", None))
            self.video_panels[key].configure(text=f"{key}: {name}")
            state = (loaded[key], id(run.measurement)) if run is not None else None
            if state is not None and state == self.opened[key]:
                continue
            changed = True
            self.opened[key] = state
            self.timeline.stop()
            player.close()
            if key in pending_keys:
                player.show_placeholder(COMPUTING)
            elif loaded[key] is None:
                player.show_placeholder("no run loaded - choose one and press Load")
            elif run is None:
                player.show_placeholder("no run")
            elif run.video_path is None:
                player.show_placeholder("video not available")
            else:
                try:
                    # the time of every frame = VideoTrack.t (same as in the Analysis tab)
                    player.open(run.video_path, t=run.measurement.video.t)
                except RuntimeError:
                    player.show_placeholder("video not available")

        # slider: the time range where BOTH runs have data, inside PLOT_RANGE_S
        start, end = PLOT_RANGE_S
        for run in self.shown.values():
            r = run.result
            for t in (r.t_imu, r.t_video):
                if len(t):
                    start, end = max(start, t[0]), min(end, t[-1])
        # ◀ / ▶ go exactly one frame of the video with the higher frame rate (Timeline.step
        # steps along frame_times); without any video: Timeline.NO_VIDEO_STEP_S
        with_video = [run for key, run in self.shown.items() if self.players[key].frame_count]
        fastest = max(with_video, key=lambda run: np.nan_to_num(run.measurement.video.fps),
                      default=None)
        self.timeline.frame_times = fastest.measurement.video_t_sync if fastest else None
        if not self.shown or start >= end:
            self.timeline.set_range(0.0, 0.0, time_value=0.0)
            return
        # a video changed (other run loaded): start at t₀, so both runs are seen at the
        # maximum extension; otherwise stay at the current time
        self.timeline.set_range(start, end, time_value=0.0 if changed else None)

    def _on_time(self, t_sync):
        """The timeline moved: frame of both videos, cursor line in the plots, time label."""
        for key, run in self.shown.items():
            player = self.players[key]
            if not player.frame_count:
                continue
            # t_sync -> video clock, exactly as in the Analysis tab (AnalysisTab._on_time)
            t_video = t_sync + run.measurement.t_video_event
            half_frame = 0.5 * np.median(np.diff(player.t)) if len(player.t) > 1 else 0.0
            if t_video < player.t[0] - half_frame or t_video > player.t[-1] + half_frame:
                player.show_placeholder("no video at this time")
            else:
                player.show_time(t_video)
        self.cursor.move(t_sync)
        self.timeline.text.set(f"t = {t_sync:+.2f} s relative to t₀" if self.shown else "")
