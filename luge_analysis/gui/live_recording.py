"""
live_recording.py - "Live recording" window: records a video with the camera and shows the detected markers live.
"""

import os
import re
import threading
import time
import tkinter as tk
from collections import deque
from tkinter import messagebox, ttk

import cv2
import numpy as np

from .. import config
from ..video_tracking import _detect_raw, _make_detectors, _marker_specs
from .widgets import VideoPlayer

VIDEO_EXTENSION = ".mp4"
FOURCC = "mp4v"              # codec of the saved video (OpenCV can always read it)
FPS_TOLERANCE = 0.01         # measured frame rate differs by more than 1 % -> file is corrected
MIN_MARKER_PX = 40           # smaller markers are often missed (same hint as check_markers.py)
HISTORY_S = 2.0              # "both markers found" rate over this many seconds
SHOW_EVERY_MS = 40           # the live picture is updated about 25 times per second
CAMERA_INDEX = 0             # the (only) camera of the laptop
RECORD_BUTTON_PX = 64        # size of the round record button


def safe_name(name):
    """Only letters, digits, - and _ (usable as file name on every system)."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")


def next_free_name(prefix="test"):
    """test_1, test_2, ...: the next number that is used neither in data/video nor in data/imu."""
    numbers = [0]
    for folder in (config.VIDEO_FOLDER, config.IMU_FOLDER):
        if os.path.isdir(folder):
            for file in os.listdir(folder):
                # e.g. test_3.mp4, test_3.csv or test_3_filtered.csv -> 3
                match = re.fullmatch(rf"{prefix}_(\d+)(_filtered)?\.\w+", file)
                if match:
                    numbers.append(int(match.group(1)))
    return f"{prefix}_{max(numbers) + 1}"


# =============================================================================
# Camera thread: reads every frame and writes it while recording
# =============================================================================
class CameraThread(threading.Thread):
    """
    Reads the camera (or, for testing, a video file played in real time) in its
    own thread. latest() returns the newest frame for the live picture; between
    start_recording() and stop_recording() EVERY frame is written to the file.
    All values that both threads use are protected by self.lock.
    """

    def __init__(self, source):
        """Open the camera (index) or video file (path). Raises RuntimeError if that fails."""
        super().__init__(daemon=True)            # daemon: ends together with the program
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(f"Could not open the camera {source!r}.")
        # a video file is played at its own speed (test without camera)
        self.file_fps = None
        if isinstance(source, str):
            fps = self.capture.get(cv2.CAP_PROP_FPS)
            self.file_fps = fps if fps and fps > 1 else 30.0
        self.lock = threading.Lock()
        self.running = True
        self.frame = None                        # newest frame (BGR)
        self.frame_times = deque(maxlen=120)     # arrival times of the last frames [s]
        self.writer = None                       # cv2.VideoWriter while recording, else None
        self.n_written = 0                       # number of recorded frames
        self.first_time = self.last_time = None  # time of the first / last recorded frame
        self.error = None                        # error text if the camera stopped

    def run(self):
        """Thread loop: read frames until stop() is called or the camera fails."""
        next_due = time.perf_counter()
        while self.running:
            success, frame = self.capture.read()
            if not success:
                self.error = "The camera delivers no more pictures."
                break
            if self.file_fps:                    # file: wait like a real camera would
                next_due += 1 / self.file_fps
                time.sleep(max(0.0, next_due - time.perf_counter()))
            now = time.perf_counter()
            with self.lock:
                self.frame = frame
                self.frame_times.append(now)
                if self.writer is not None:      # recording: write EVERY frame
                    self.writer.write(frame)
                    self.n_written += 1
                    if self.first_time is None:
                        self.first_time = now
                    self.last_time = now
        self.capture.release()

    def latest(self):
        """The newest frame (None before the first frame)."""
        with self.lock:
            return self.frame

    def measured_fps(self):
        """Frame rate of the camera measured over the last frames (None = not known yet)."""
        with self.lock:
            times = list(self.frame_times)
        if len(times) < 10 or times[-1] <= times[0]:
            return None
        return (len(times) - 1) / (times[-1] - times[0])

    def start_recording(self, path, fps):
        """Start writing every frame to `path` (frame rate `fps` in the file header)."""
        frame = self.latest()
        if frame is None:
            raise RuntimeError("No camera picture yet.")
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*FOURCC), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not create the video file {path}.")
        with self.lock:
            self.n_written = 0
            self.first_time = self.last_time = None
            self.writer = writer

    def stop_recording(self):
        """Stop writing. Returns (number of frames, real frame rate or None)."""
        with self.lock:
            writer, self.writer = self.writer, None
            n, first, last = self.n_written, self.first_time, self.last_time
        if writer is not None:
            writer.release()
        fps = (n - 1) / (last - first) if n > 1 and last > first else None
        return n, fps

    def stop(self):
        """End the thread (waits at most 2 s) and close a running recording."""
        self.running = False
        self.join(timeout=2.0)
        self.stop_recording()


def rewrite_with_fps(source_path, target_path, fps):
    """Copy a video into a new file with another frame rate in its header (same frames)."""
    reader = cv2.VideoCapture(source_path)
    writer = None
    try:
        while True:
            success, frame = reader.read()
            if not success:
                break
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(target_path, cv2.VideoWriter_fourcc(*FOURCC), fps,
                                         (width, height))
            writer.write(frame)
    finally:
        reader.release()
        if writer is not None:
            writer.release()


# =============================================================================
# The window
# =============================================================================
class LiveRecordingWindow(tk.Toplevel):
    """
    Name, live picture with the detected markers, round record button (start / stop).
    on_saved(path) is called after a video was saved (the main window then chooses
    it in the Recording list, so it can be tracked with "Load data").
    """

    def __init__(self, parent, on_saved=None):
        """Build the window (the camera is only opened with the "Open camera" button)."""
        super().__init__(parent)
        self.title("Live recording")
        # never higher / wider than the screen (otherwise the record button is cut off)
        width = min(1000, int(self.winfo_screenwidth() * 0.9))
        height = min(760, int(self.winfo_screenheight() * 0.8))
        self.geometry(f"{width}x{height}+30+20")
        self.on_saved = on_saved
        self.camera = None              # CameraThread while the camera is open
        self.recording_path = None      # temporary file while recording
        self.final_path = None          # data/video/<name>.mp4
        self.record_start = None        # wall clock time when the recording started [s]
        self.after_id = None            # id of the next live picture update (to cancel it)
        self.detectors = _make_detectors()
        self.specs = _marker_specs()
        # "both found" of the last HISTORY_S seconds of live pictures
        self.both_history = deque(maxlen=int(HISTORY_S * 1000 / SHOW_EVERY_MS))

        # ---- name + open camera -------------------------------------------------------
        top = ttk.Frame(self, padding=8)
        top.pack(side="top", fill="x")
        ttk.Label(top, text="Name:").pack(side="left")
        self.name = tk.StringVar(value=next_free_name())
        self.name_entry = ttk.Entry(top, textvariable=self.name, width=24)
        self.name_entry.pack(side="left", padx=(4, 4))
        ttk.Label(top, text=f"→ saved as data/video/<name>{VIDEO_EXTENSION}  (IMU file: "
                            "data/imu/<name>.csv)", foreground="gray").pack(side="left")
        ttk.Button(top, text="Open camera", command=self.open_camera).pack(side="right")

        # ---- record button like on a phone camera (packed BEFORE the picture, at the
        #      bottom, so it can never be pushed out of the window) ----------------------
        # three columns: status text | record button | Close; outer columns equally wide,
        # so the button stays in the middle
        bottom = tk.Frame(self, pady=6)
        bottom.pack(side="bottom", fill="x")
        bottom.columnconfigure(0, weight=1, uniform="side")
        bottom.columnconfigure(2, weight=1, uniform="side")
        self.rec_text = tk.StringVar(value="Open the camera first")
        tk.Label(bottom, textvariable=self.rec_text, fg="#c00000", anchor="e",
                 font=("TkDefaultFont", 11, "bold")).grid(row=0, column=0, sticky="e", padx=12)
        # red circle = start, red square = stop (click or space bar)
        self.record_button = tk.Canvas(bottom, width=RECORD_BUTTON_PX, height=RECORD_BUTTON_PX,
                                       highlightthickness=0, cursor="hand2")
        self.record_button.grid(row=0, column=1)
        self.record_button.bind("<Button-1>", lambda _event: self.toggle_recording())
        self.bind("<space>", self._on_space)
        ttk.Button(bottom, text="Close", command=self.close).grid(row=0, column=2, sticky="e",
                                                                  padx=12)
        self._draw_record_button()

        # ---- marker status (above the record button) ------------------------------------
        self.marker_text = tk.StringVar(value="")
        tk.Label(self, textvariable=self.marker_text, anchor="w", justify="left",
                 font=("TkFixedFont", 10)).pack(side="bottom", fill="x", padx=8, pady=(6, 0))

        # ---- live picture: the rest of the window ---------------------------------------
        self.player = VideoPlayer(self, width=640, height=360)
        self.player.pack(fill="both", expand=True, padx=8)
        self.player.show_placeholder("Press 'Open camera'")
        self.protocol("WM_DELETE_WINDOW", self.close)

    def _draw_record_button(self):
        """White ring + red circle (ready), red square (recording), grey (no camera)."""
        c, size = self.record_button, RECORD_BUTTON_PX
        c.delete("all")
        c.create_oval(3, 3, size - 3, size - 3, outline="#909090", width=4, fill="white")
        if self.camera is None:
            c.create_oval(12, 12, size - 12, size - 12, fill="#c8c8c8", outline="")
        elif self.recording_path is None:
            c.create_oval(12, 12, size - 12, size - 12, fill="#e02020", outline="")
        else:
            m = size * 0.32
            c.create_rectangle(m, m, size - m, size - m, fill="#e02020", outline="")

    def _on_space(self, _event):
        """Space bar = record button (except while typing the name)."""
        if self.focus_get() is not self.name_entry:     # typing a name: space is a character
            self.toggle_recording()

    def toggle_recording(self):
        """Record button / space bar: start when ready, stop while recording."""
        if self.recording_path is None:
            self.start_recording()
        else:
            self.stop_recording()

    # -------------------------------------------------------------------------
    # Camera
    # -------------------------------------------------------------------------
    def open_camera(self, source=None):
        """Open the laptop camera - or a video file as source (for tests)."""
        if self.recording_path is not None:      # never switch the camera while recording
            return
        if source is None:
            source = CAMERA_INDEX
        self._close_camera()
        self.player.show_placeholder("Opening the camera ...")
        self.update()                            # show the text, opening can take a few seconds
        try:
            self.camera = CameraThread(source)
        except RuntimeError as error:
            self.player.show_placeholder(str(error))
            return
        self.camera.start()
        self.rec_text.set("Ready - press ● (or space)")
        self._draw_record_button()
        self._show_live()

    def _close_camera(self):
        """Stop the live picture updates and the camera thread."""
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None
        if self.camera is not None:
            self.camera.stop()
            self.camera = None

    def _show_live(self):
        """Newest frame + detected markers into the window, about 25 times per second."""
        camera = self.camera
        if camera is None:
            return
        if camera.error and camera.latest() is None:
            self.player.show_placeholder(camera.error)
        frame = camera.latest()
        if frame is not None:
            view = frame.copy()                  # draw on a copy: the recording stays clean
            self.marker_text.set(self._draw_markers(view))
            self.player.show_image(view)
        if self.recording_path is not None:
            seconds = time.perf_counter() - self.record_start
            self.rec_text.set(f"● REC  {int(seconds // 60):02d}:{seconds % 60:04.1f}")
        self.after_id = self.after(SHOW_EVERY_MS, self._show_live)

    def _draw_markers(self, frame):
        """Detect marker A and B with the tracking detector, draw them, return the status text."""
        # same picture preparation as the video tracking: grey, reduced to VIDEO_MAX_DETECT_WIDTH
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = 1.0
        if config.VIDEO_MAX_DETECT_WIDTH and gray.shape[1] > config.VIDEO_MAX_DETECT_WIDTH:
            scale = config.VIDEO_MAX_DETECT_WIDTH / gray.shape[1]
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        candidates = _detect_raw(self.detectors, gray)
        lines = []
        found_both = True
        for label in ("A", "B"):
            # several candidates: the biggest one (m[2] = side length in pixels)
            found = max(candidates[label], key=lambda m: m[2]) if candidates[label] else None
            marker_id = self.specs[label][1]
            if found is None:
                found_both = False
                lines.append(f"Marker {label} (ID {marker_id}):  NOT FOUND")
                continue
            pts = (found[3] / scale).astype(np.int32)
            cv2.polylines(frame, [pts], True, (0, 255, 0), 3)
            cv2.putText(frame, label, tuple(int(v) for v in pts[0]), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, (0, 255, 0), 3)
            hint = "   <- small, move the camera closer" if found[2] < MIN_MARKER_PX else ""
            lines.append(f"Marker {label} (ID {marker_id}):  found, {found[2]:.0f} px{hint}")
        self.both_history.append(found_both)
        fps = self.camera.measured_fps() if self.camera is not None else None
        lines.append(f"Both found in the last {HISTORY_S:.0f} s: {np.mean(self.both_history):.0%}"
                     + (f"      camera: {fps:.1f} frames/s" if fps else ""))
        return "\n".join(lines)

    # -------------------------------------------------------------------------
    # Recording
    # -------------------------------------------------------------------------
    def start_recording(self):
        """Check the name and start writing into a temporary file in data/video."""
        if self.camera is None or self.recording_path is not None:
            return
        name = safe_name(self.name.get())
        if not name:
            messagebox.showerror("Live recording", "Please enter a name.", parent=self)
            return
        self.name.set(name)
        final_path = os.path.join(config.VIDEO_FOLDER, name + VIDEO_EXTENSION)
        if os.path.exists(final_path):           # never overwrite an existing recording
            messagebox.showerror("Live recording",
                                 f"data/video/{name}{VIDEO_EXTENSION} already exists.\n"
                                 "Please choose another name.", parent=self)
            return
        # frame rate for the file header: measured if possible, else what the camera reports
        fps = self.camera.measured_fps() or self.camera.capture.get(cv2.CAP_PROP_FPS) or 30.0
        os.makedirs(config.VIDEO_FOLDER, exist_ok=True)
        # temporary file starts with "." -> not shown in the Recording list while recording
        recording_path = os.path.join(config.VIDEO_FOLDER, f".{name}.recording{VIDEO_EXTENSION}")
        try:
            self.camera.start_recording(recording_path, fps)
        except RuntimeError as error:
            messagebox.showerror("Live recording", str(error), parent=self)
            return
        self.recording_path, self.final_path = recording_path, final_path
        self.recording_fps = fps
        self.record_start = time.perf_counter()
        self.name_entry.state(["disabled"])
        self.focus_set()                 # space bar stops the recording, not typing in the name
        self._draw_record_button()

    def stop_recording(self):
        """Stop and ask: save as data/video/<name>.mp4 (with the measured frame rate) or discard."""
        if self.camera is None or self.recording_path is None:
            return
        n_frames, real_fps = self.camera.stop_recording()
        recording_path, final_path = self.recording_path, self.final_path
        self.recording_path = None
        self._draw_record_button()
        self.name_entry.state(["!disabled"])
        name = os.path.splitext(os.path.basename(final_path))[0]
        if not messagebox.askyesno(
                "Live recording",
                f"Save the video as data/video/{name}{VIDEO_EXTENSION}?\n\n"
                f"(Save the IMU file as data/imu/{name}.csv, then '{name}' in the "
                "Recording list loads video + IMU together.)", parent=self):
            if os.path.exists(recording_path):
                os.remove(recording_path)
            self.rec_text.set("Recording discarded")
            return
        self.rec_text.set("Saving ...")
        self.update()
        try:
            if n_frames < 2 or real_fps is None:
                raise RuntimeError("The recording is too short.")
            if abs(real_fps - self.recording_fps) / self.recording_fps > FPS_TOLERANCE:
                # the camera was slower / faster than assumed: correct the frame rate in the file
                rewrite_with_fps(recording_path, final_path, real_fps)
                os.remove(recording_path)
            else:
                os.replace(recording_path, final_path)
        except Exception as error:
            if os.path.exists(recording_path):
                os.remove(recording_path)
            self.rec_text.set("Not saved")
            messagebox.showerror("Live recording", f"Not saved: {error}", parent=self)
            return
        self.rec_text.set(f"Saved: data/video/{os.path.basename(final_path)}  "
                          f"({n_frames} frames, {real_fps:.1f} frames/s)")
        self.name.set(next_free_name())
        if self.on_saved is not None:
            self.on_saved(final_path)

    def close(self):
        """Close the window; a running recording is stopped first (after asking)."""
        if self.recording_path is not None:
            if not messagebox.askyesno("Live recording",
                                       "A recording is running. Stop it?", parent=self):
                return
            self.stop_recording()
        self._close_camera()
        self.destroy()
