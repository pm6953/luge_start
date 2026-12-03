"""
app.py                            Owner: Pia
======

Main window: Recording list, Load data, Save measurement, Live recording,
Open video / IMU CSV, the tabs and the status line. Start with  python main.py.
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from .. import config
from . import storage
from .analysis_tab import AnalysisTab
from .live_recording import LiveRecordingWindow
from .data_sources import (check_measurement, find_recordings, load_imu, load_video,
                           recording_label, synchronize_measurement)
from .measurement_tab import MeasurementTab


# =============================================================================
# Main window
# =============================================================================
class LugeStartApp:

    def __init__(self, window):
        self.window = window
        self.window.title(config.WINDOW_TITLE)
        self.window.geometry(config.WINDOW_SIZE)
        try:
            self.window.state("zoomed")     # maximized (Windows): room for two videos
        except tk.TclError:
            pass                            # not supported on this system: normal size

        # The measured data (None as long as nothing is loaded)
        self.video = None          # VideoTrack
        self.imu = None            # ImuData
        self.measurement = None    # SynchronizedMeasurement (needs both)
        self.sync_warnings = []    # warnings of the synchronization (texts)
        self.sync_error = None     # error text if the synchronization failed
        self.sync_check = None     # do video and IMU fit? (see synchronize_measurement)
        self.video_path = None     # file of the loaded video (copied when saving)
        self.imu_path = None       # file of the loaded IMU data
        self.recording_name = "measurement"   # default name when saving
        self.saved_folder = None   # folder of a loaded saved measurement (None = raw files)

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
        # Record a new video with the camera (markers shown live) -> data/video/<name>.mp4
        tk.Button(button_row, text="● Live recording",
                  command=self.open_live_recording).pack(side="right", padx=(0, 10))
        self.live_window = None

        # ---- status line -------------------------------------------------------
        # packed BEFORE the tabs (side="bottom"), so it stays visible when the
        # tabs need more height than the window has
        tk.Label(window, textvariable=self.status, bg="lightgray", anchor="w",
                 relief="sunken", padx=8, pady=4).pack(side="bottom", fill="x", padx=10, pady=10)

        # ---- tabs (notebook step 6) --------------------------------------------
        notebook = ttk.Notebook(window)
        notebook.pack(fill="both", expand=True, padx=10)
        self.measurement_tab = MeasurementTab(notebook)
        notebook.add(self.measurement_tab, text="Measurement")
        self.analysis_tab = AnalysisTab(notebook)
        notebook.add(self.analysis_tab, text="Analysis")
        # markers are drawn in the Analysis plots as well
        self.measurement_tab.on_markers_changed = self.refresh_analysis
        self.window.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        if self.live_window is not None and self.live_window.winfo_exists():
            self.live_window.close()
            if self.live_window.winfo_exists():     # recording still running, user said no
                return
        self.measurement_tab.close_video()
        self.analysis_tab.close_video()
        self.window.destroy()

    # -------------------------------------------------------------------------
    # Button callbacks
    # -------------------------------------------------------------------------
    def open_live_recording(self):
        """Window with the live camera: markers shown live, Start / Stop recording."""
        if self.live_window is not None and self.live_window.winfo_exists():
            self.live_window.lift()
            return
        self.live_window = LiveRecordingWindow(self.window, on_saved=self.live_video_saved)

    def live_video_saved(self, path):
        """
        A live recording was saved: it is chosen in the Recording list, so that
        "Load data" analyses it like every other recording (video tracking of Ines).
        """
        self.refresh_recording_list()
        name = os.path.splitext(os.path.basename(path))[0]
        files = find_recordings().get(name)
        label = recording_label(name, files) if files else None
        if label in self.recordings:
            self.recording_choice.set(label)
        self.status.set(f"Live recording saved: data/video/{name}.mp4 - press 'Load data' to "
                        "analyse it" + ("" if files and files.get("imu") else
                                        f" (IMU file: data/imu/{name}.csv)"))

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
        self.saved_folder = None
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
        self.saved_folder = None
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
        self.saved_folder = folder
        self.recording_name = info.get("name", "measurement")
        self.sync_warnings = list(info.get("sync_warnings", []))
        self.sync_error = None
        # older saved measurements have no (or an older form of the) sync check -> run Ines' check again
        self.sync_check = info.get("sync_check")
        if not self.sync_check or "warning" not in self.sync_check:
            self.sync_check = check_measurement(measurement)
        self.measurement_tab.set_markers(markers)
        self.refresh_plots()
        self.status.set(f"Saved measurement loaded: {os.path.basename(folder)} "
                        f"({len(markers)} markers"
                        + (", original video not found)" if video_path is None else ")"))

    def save_measurement(self):
        """Save video, signals and markers into a new folder in results/."""
        if self.measurement is None:
            messagebox.showinfo("Save measurement",
                                "Nothing to save: load a recording with video AND IMU first "
                                "(the synchronization must have worked).")
            return
        name = simpledialog.askstring("Save measurement", "Name of the measurement:",
                                      initialvalue=self.recording_name, parent=self.window)
        if not name:
            return
        self.status.set("Saving (copying the video) ...")
        self.window.update()
        try:
            folder = storage.save_measurement(
                config.SAVED_FOLDER, name, self.measurement,
                video_path=self.video_path, markers=self.measurement_tab.markers,
                extra_info={"source_video": self.video_path, "source_imu": self.imu_path,
                            "sync_warnings": self.sync_warnings,
                            "sync_check": self.sync_check,
                            "plot_view": self.measurement_tab.plot_view()})
        except Exception as error:
            messagebox.showerror("Save error", f"Could not save the measurement:\n{error}")
            return
        self.refresh_recording_list()
        self.status.set(f"Saved: {folder}")
        report = os.path.join(folder, storage.REPORT_FILE)
        text = (f"Measurement saved in:\n{folder}\n\n"
                f"{storage.REPORT_FILE}: the report with all key figures and plots\n"
                f"{storage.DATA_FILE}: the data, so that the measurement can be opened "
                "again ('[saved] ...' in the Recording list)\n"
                f"{storage.VIDEO_FILE}{os.path.splitext(self.video_path or '')[1].lower()}: "
                "a copy of the video")
        if hasattr(os, "startfile"):         # Windows: offer to open the PDF
            if messagebox.askyesno("Save measurement", text + "\n\nOpen the report now?"):
                os.startfile(report)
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
        self.sync_check = None
        if self.video is None:
            self.status.set(self.status.get() + "  -  Please also open the video: "
                            "both files are needed for the synchronization.")
        elif self.imu is None:
            self.status.set(self.status.get() + "  -  Please also open the IMU CSV: "
                            "both files are needed for the synchronization.")
        else:
            try:
                self.measurement, self.sync_warnings, self.sync_check = \
                    synchronize_measurement(self.video, self.imu)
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
        self.measurement_tab.set_sync_check(self.sync_check if self.measurement else None)
        self.refresh_analysis()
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


    def refresh_analysis(self):
        """Analysis tab with the loaded measurement, its video and the current markers."""
        self.analysis_tab.show(self.measurement, self.measurement_tab.markers,
                               video_path=self.video_path)


def run_app():
    window = tk.Tk()
    LugeStartApp(window)
    window.mainloop()   # keeps the window open (notebook step 1)
