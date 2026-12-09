# luge_start

Measurement of the luge start with a **camera + ArUco marker** and an **IMU**,
synchronisation of both measurements and a **Tkinter GUI** that shows, analyses, compares
and saves the measurement.

## Environment setup

Tested with Python 3.11 on Windows. Tkinter is needed for the GUI: it comes with the
python.org installer for Windows (option "tcl/tk and IDLE", on by default). In the project folder
(the folder that contains `main.py` and `requirements.txt`), in a fresh virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

`requirements.txt` installs opencv-python (>= 4.7, needed for `cv2.aruco.ArucoDetector`, < 5), numpy (< 3),
pandas (< 4), scipy (< 2), matplotlib (< 4) and pillow (< 13, the video picture in the GUI).
The upper bounds keep the major versions that were tested; the tested versions are listed in the comment
at the top of `requirements.txt`.
If PowerShell refuses to run `activate` (execution policy), use `.venv\Scripts\activate.bat` in cmd, or
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` in PowerShell.
On Windows, if `python` opens the Microsoft Store instead of starting Python, use the Python launcher:
`py -3.11 -m venv .venv`.

## Quick start

```bash
python main.py
```

1. Put the recordings into `data/`: a video and an IMU file with the SAME name belong together,
   e.g. `data/video/test_7.mp4` + `data/imu/test_7.csv` (upper / lower case in the file names does not matter).
   (Or record a new video with **● Live recording**: the markers are shown live and the video is
   saved as `data/video/<name>.mp4` with the measured frame rate.)
2. Choose the recording in the **Recording** list and press **Load data**
   (or open single files with **Open video** / **Open IMU CSV**).
   The marker is tracked (progress in the status line), then video and IMU are synchronized.
3. **Measurement** tab: video + camera position x, y [m], acceleration a_x, a_y, a_z [m/s²] and angular
   velocity ω_x, ω_y, ω_z [°/s] (IMU) on one common time axis. All signals are shown by default; the
   checkboxes above the plots hide single signals or whole plots.
   The red line t₀ is the maximum extension, where video and IMU are aligned.
   Play / slider / click in a plot move video and cursor together; **Add marker** marks a moment.
   The sync check shows whether video and IMU fit together.
4. **Analysis** tab: the key figures of the start (see "Key figures" below)
   with video player and plots of the IMU velocity, the position x (video) and the forward acceleration.
5. **Comparison** tab: two runs side by side (see "Comparison tab" below).
6. **Save measurement**: one folder per measurement in `results/` with `report.pdf` (see "PDF report"),
   `data.npz` (signals + markers) and a copy of the video. It appears as `[saved] ...` in the Recording
   list and loads again without tracking.

To check the markers before a recording (camera position, light, marker size):

```bash
python -m luge_analysis.check_markers        # camera 0, or a camera number / video file
```

## Project structure

```
main.py                     starts the GUI
luge_analysis/              the modules
    video_tracking.py         camera + ArUco markers -> x, y
    check_markers.py          check the markers before recording
                              (python -m luge_analysis.check_markers)
    imu_processing.py         IMU CSV -> filtered a_x..a_z, ω_x..ω_z
    event_detection/          maximum extension in the video and in the IMU
        video.py                minimum of x(t) before the final pull
        imu.py                  forward velocity changes from - to + before the pull;
                                also the maximum forward acceleration (value and time)
    synchronization.py        common time axis + sync check
    gui/                      GUI: Measurement, Analysis and Comparison tab, live recording, saving, PDF report
    models.py                 data types passed between the modules
    config.py                 all settings (marker size, CSV columns, folders, ...)
data/                       input files only
    video/                    videos (*.mp4)
    imu/                      IMU recordings (*.csv)
results/                    saved measurements (not in git, see .gitignore)
notebooks/
    lecture/                  lecture notebooks 00_Colored_Marker_Tracking.ipynb, 01_ArUco_Marker_Tracking.ipynb,
                              02_Tkinter_GUI.ipynb and the marker images marker.png, marker_42.png
    experiments/              empty; not in git (git does not store empty folders)
```

## Files

Every Python file starts with a short description of what it does.

| File | Content |
|------|---------|
| `main.py` | starts the GUI |
| `luge_analysis/config.py` | all settings in one place (video / marker, IMU, GUI) |
| `luge_analysis/models.py` | data types ImuData, VideoTrack, SynchronizedMeasurement |
| `luge_analysis/video_tracking.py` | marker tracking → sled position x, y in metres |
| `luge_analysis/check_markers.py` | live check of both markers with the same detector as the tracking |
| `luge_analysis/imu_processing.py` | read the Xsens DOT CSV, time axis in s, 5 Hz low-pass filter → t, ax, ay, az, gx, gy, gz |
| `luge_analysis/event_detection/video.py` | maximum extension in the video signal |
| `luge_analysis/event_detection/imu.py` | maximum extension in the IMU signal; maximum forward acceleration (value and time) |
| `luge_analysis/event_detection/__init__.py` | passes both event functions on |
| `luge_analysis/synchronization.py` | synchronisation of both measurements + sync check |
| `luge_analysis/gui/app.py` | main window: Recording list, Load data, Save measurement, tabs, status line |
| `luge_analysis/gui/measurement_tab.py` | Measurement tab: video + synchronized plots, markers, sync check display, explanation of t₀ |
| `luge_analysis/gui/analysis_tab.py` | Analysis tab: video player, key figures table, plots of IMU velocity, position x and forward acceleration |
| `luge_analysis/gui/comparison_tab.py` | Comparison tab: two runs with videos, overlay plot and comparison table; data for the PDF comparison page |
| `luge_analysis/gui/live_recording.py` | Live recording window: camera picture with live marker check, record button |
| `luge_analysis/gui/widgets.py` | video player, time slider, plots, cursor |
| `luge_analysis/gui/data_sources.py` | loading (video tracking, IMU filtering), synchronization and sync check: the GUI calls these parts of the other modules through it |
| `luge_analysis/gui/analysis.py` | the 8 key figures (see "Key figures") + tracking-jump check; uses the IMU functions of `event_detection/imu.py` directly |
| `luge_analysis/gui/storage.py` | "Save measurement": report.pdf + data.npz + video copy per measurement in results/; loads them again |
| `luge_analysis/gui/report.py` | report.pdf of a saved measurement (incl. the optional comparison page) + plot drawing shared with the GUI |
| `.gitignore` | `results/` (saved measurements with video copies are too big for git) and `desktop.ini` |

### Interfaces between the parts

```python
# IMU (imu_processing.py, event_detection/imu.py)
imu = filter_imu_csv(csv_path, cutoff_hz=5, order=4, save=True)
                                        # pandas table with columns t, ax, ay, az, gx, gy, gz  [s, m/s², °/s]
                                        # (save=True also writes <name>_filtered.csv next to the raw file)
t_imu_event = detect_imu_event(imu)     # [s], IMU clock (needs the columns "t" and "ax")
t_peak = detect_imu_peak(imu)           # [s], IMU clock: time of the highest forward acceleration
a_max = max_forward_acceleration(imu)   # [m/s²]: the highest forward acceleration (offset removed)

# Video and synchronisation (video_tracking.py, event_detection/video.py, synchronization.py)
video = track_video(video_path, progress_callback=None, debug_video_path=None)   # {"t", "x", "y", ...}  [s, m, m]
t_video_event = detect_video_event(video)  # [s], video clock
t_video_event, t_imu_event, offset = synchronize(video, imu)   # both are dictionaries; adds "t_sync" to both

# GUI (gui/data_sources.py): loading, synchronization and sync check for the GUI
load_video(path, progress_callback=None)   # video   -> VideoTrack (uses track_video)
load_imu(path)                             # IMU CSV -> ImuData (uses filter_imu_csv; a *_filtered.csv is read directly)
synchronize_measurement(video, imu)        # VideoTrack + ImuData -> (SynchronizedMeasurement, warnings, sync check)
check_measurement(measurement)             # sync check of an already synchronized measurement (e.g. a saved one)
run_sync_check(video_dict, imu_dict)       # calls check_synchronization -> {"lag", "correlation", "warning"}
                                           # (both dictionaries need "t_sync"; "warning" = its warnings as text)
sync_check_text(check)                     # sync check -> (text, background colour) for the Measurement tab
find_recordings()                          # {name: {"video": path or None, "imu": path or None}} from data/
recording_label(name, files)               # text in the Recording list, e.g. "test_3  (video only)"

# Saving (gui/storage.py, gui/report.py)
save_measurement(root_folder, name, measurement, video_path=None, markers=(), extra_info=None, comparison=None)
                                           # -> new folder in root_folder; comparison = data of the PDF comparison page
find_saved_measurements(root_folder)       # folders with a saved measurement, newest first
load_measurement(folder)                   # -> (measurement, video_path or None, markers, info)
write_report(pdf_path, measurement, markers=(), info=None, video_path=None, comparison=None)
```

`synchronize` works with dictionaries: `imu` = {"t", "ax", "ay", "az", "gx", "gy", "gz"}
(in the GUI built from ImuData by `data_sources._as_dicts`).
As long as these formats stay the same, each part can be changed independently.

## Before using real data

* Set `MARKER_LENGTH_M` in `config.py` to the size of your printed marker (see "Marker size").
* The IMU file must be an Xsens DOT CSV export: `imu_processing.read_xsens_csv` looks for the header line
  starting with `PacketCounter` and uses the columns `SampleTimeFine` (µs, converted with the fixed factor 1e-6),
  `Acc_X/Y/Z` and `Gyr_X/Y/Z`; the columns `Euler_X/Y/Z` must be present (they are dropped).
  `IMU_COLUMNS` and `IMU_TIME_TO_SECONDS` in `config.py` are NOT used by the code (see "Open points").
* Set `IMU_FORWARD_AXIS` / `IMU_FORWARD_SIGN` according to how the IMU is mounted.
* The IMU recording must start with the sled at rest for at least `IMU_REST_DURATION_S` = 1.0 s:
  the mean acceleration of this phase is subtracted as offset.

## Marker size

`MARKER_LENGTH_M = 0.11` (side length of the black square in metres, both markers) was measured with a ruler.
TODO: describe what exactly was measured (which edge, with what tool)
The value converts pixels into metres (metres per pixel = `MARKER_LENGTH_M` / median marker size in pixels),
so every position, velocity and the depth of the extension scale with it.

## Key figures

Shown in the Analysis tab, in the Comparison tab and in `report.pdf` (`gui/analysis.py`, `analyze_start` and
`key_figure_groups`). Time axis: synchronized time, t₀ = 0 = maximum extension. a_x = forward acceleration
as loaded (5 Hz low-pass, rest offset removed), no extra smoothing. IMU velocity = `forward_velocity` of
`event_detection/imu.py` (integral of a_x over the whole recording, slow drift removed with a high-pass filter),
taken unchanged and shown from t₀ up to `IMU_VELOCITY_S` = 2.0 s. It is not set to 0 at t₀ (about −0.14 to
−0.21 m/s in test_7, test_9 and test_11). "–" = no data.

The sync (`refine_offset`, `check_synchronization`) and the key figures use the same IMU velocity
(`forward_velocity`).

8 key figures in 3 groups:

| Group | Key figure | Definition | Source |
|---|---|---|---|
| Result of the start | Maximum forward acceleration [m/s²] | highest forward acceleration a_x over the WHOLE IMU recording (rest offset removed, 5 Hz low-pass); value from `max_forward_acceleration`, time from `detect_imu_peak` (both `event_detection/imu.py`). Assumption: a recording contains only the start, so this maximum belongs to the start pull (in test_7, test_9 and test_11 it lies 0.34–0.80 s after t₀) | IMU |
| | Max velocity (end of the acceleration phase) [m/s, km/h] | IMU velocity at the end of the acceleration phase | IMU |
| | Velocity 0.5 s after t₀ [m/s] | IMU velocity 0.5 s after t₀ (`VELOCITY_AFTER_T0_S` = (0.5, 1.0)). If the acceleration phase is shorter than the time given, the value lies after the end of the phase (e.g. test_7: duration 0.61 s) | IMU |
| | Velocity 1.0 s after t₀ [m/s] | IMU velocity 1.0 s after t₀ (as above) | IMU |
| | Mean acceleration of the phase [m/s²] | (max velocity − IMU velocity at t₀) / duration of the acceleration phase | IMU |
| Timing | Duration of the acceleration phase (t₀ until a_x < 0) [s] | from t₀ to the first zero crossing of a_x (from ≥ 0 to < 0) after the a_x peak; this peak is the largest a_x between t = −1 s and `SEARCH_AFTER_S` = 4.0 s (`find_acceleration_end`) | IMU |
| | Start of the pull relative to t₀ (negative = before t₀) [s] | start of the connected part with a_x > `PULL_START_THRESHOLD_MS2` = 0.2 m/s² that contains t₀; "–" if a_x ≤ 0.2 at t₀, or if the connected part already starts at the beginning of the recording (`find_pull_start`) | IMU |
| Compression (at t₀) | Depth of the max extension (behind start) [m] | distance of the position x at t₀ behind the start position x = 0 | video |

Above the table a warning row appears if the video position jumps faster than `JUMP_SPEED_MS` = 8 m/s
between two frames with a position less than 0.3 s apart (`find_tracking_jumps`).

Values of the recordings used as examples in this README (computed with the current code):

| Recording | Maximum forward acceleration | its time after t₀ | Sync check: correlation, best shift |
|---|---|---|---|
| test_7 | 3.22 m/s² | 0.34 s | 0.97, −0.03 s |
| test_9 | 1.47 m/s² | 0.80 s | 0.97, +0.00 s |
| test_11 | 1.95 m/s² | 0.43 s | 0.97, +0.00 s |

## Comparison tab

Compares two runs, **A** (blue, solid line, ○ maximum) and **B** (orange, dashed line, □ maximum).

- Sources in both lists: `[saved] ...` (a saved measurement from `results/`), `[current] <name>` (the
  measurement loaded in the Measurement tab) and `[recording] ...` (video + IMU file from `data/`).
- Choosing an entry in a list only selects it ("not loaded - press Load"); the **Load** button next to
  the list loads it. A and B are independent. A `[recording]` needs the video tracking first: about
  4–14 s (measured: test_11 about 4 s, test_7 about 10–12 s, test_9 about 14 s). It runs in the background
  ("computing…" in that run's video panel and table column); pressing Load again on that side stops it and
  loads the newly selected run. Computed runs are kept until **Refresh**.
- Both runs are aligned at t₀ (synchronized time of each run). Two videos side by side with one shared
  Play / slider: both show the frame at the same t_sync. The slider covers the time where both runs have
  data, at most −3 … 4 s.
- One overlay plot: forward acceleration a_x and IMU velocity of both runs over 0 … 4 s after t₀
  (`COMPARISON_X_MIN_S`, `COMPARISON_X_MAX_S` in `gui/report.py`), t₀ line, maximum markers, cursor line.
- One table: Quantity | Run A | Run B | Difference (B − A), the same key figures as in the Analysis tab
  (only those that both runs have). Note below the table: both runs are aligned at t₀; small differences
  can lie within the measurement error.

## PDF report

`report.pdf` of a saved measurement (`gui/report.py`, `write_report`):

1. overview: files, event times, sync check, key figures table, markers
2. signals as in the Measurement tab (the plots and signals that were switched on when saving)
3. analysis plots as in the Analysis tab
4. video frames at t₀ and at every marker (only if the video copy exists)
5. **Comparison** (optional): the checkbox "Add comparison to the PDF when saving" in the Comparison tab
   decides. When it is on, the two runs LOADED in the Comparison tab are added, whatever their source
   (`[saved]`, `[current]`, `[recording]`) and whichever measurement is saved; both must be loaded (none
   computing or failed), otherwise the app says why the page is missing. The page shows the run names,
   their sync checks, the overlay plot, the comparison table and the date of the comparison. It is a
   snapshot at the time of saving: the compared runs are NOT stored in `data.npz`, so the comparison
   cannot be rebuilt from the saved folder.

## IMU: notes and answers
*This section contains the first notes and answers, written before the measurements. Where they differ
from the current code, this is stated in the notes after them.*

- Terminology: "alpha" in the task is understood by the team as the linear acceleration (a_x, a_y, a_z);
  the angular velocity is ω (ω_x, ω_y, ω_z).
- The IMU is fixed to the centre of the luge.
- Orientation (right-hand rule):
  - x-axis: forward in travel direction
  - y-axis: points to the left
  - z-axis: points up
- Expected accelerations (initial estimate before the measurements; the values for x are an AI guess):
  - z = +9.81 m/s²
  - y = ±0
  - x = 0 at rest; about ±5–6 m/s² during the backward / forward movement; 8–9 m/s² at the release from the
    maximum extension
  - *Note: measured maximum forward acceleration (rest offset removed, 5 Hz low-pass): test_7 3.22 m/s²,
    test_9 1.47 m/s², test_11 1.95 m/s² (range 1.47–3.22 m/s²), much lower than the initial estimate.*
- 6 channels: ax, ay, az, ωx, ωy, ωz. ax is the most important one.

### CSV file (Xsens DOT)
Xsens DOT Manual: https://www.xsens.com/hubfs/Downloads/Manuals/Xsens%20DOT%20User%20Manual.pdf
- Sensor: Xsens DOT, recording mode at 60 Hz (range ±16 g, ±2000 °/s -> no clipping expected).
- Columns used: SampleTimeFine (time), Acc_X/Y/Z [m/s²], Gyr_X/Y/Z.
  Everything else (Euler, quaternions, FreeAcc, magnetometer) is ignored.
- Time: SampleTimeFine in µs -> IMU_TIME_TO_SECONDS = 1e-6.
  - *Note: `IMU_TIME_TO_SECONDS` in `config.py` is currently not used; the factor 1e-6 is built into
    `imu_processing.filter_imu_csv` (see "Open points").*
- Gyro unit: °/s (Xsens DOT "rate quantities" export, confirmed by the manual and the test data). No conversion
  in the code. Metadata lines above the header are skipped by `read_xsens_csv`.
  - Measured in test_7, test_9 and test_11: the mean |ω| per axis at rest (the first `IMU_REST_DURATION_S` = 1.0 s)
    is 0.4–2.6 °/s; the maximum over the recording is 6.7 °/s (test_11), 21.0 °/s (test_9) and 43.0 °/s (test_7).

### Drift & noise
- low-pass filter: Butterworth with around 10–20 Hz cutoff
  - *Note: the code uses 5 Hz: `cutoff_hz=5` (4th order, `filtfilt`) in `imu_processing.filter_imu_csv`.*
- use filtfilt

### How do you detect the maximum extension, and how reliable is it?
- Maximum extension = end of the compression: arms fully stretched forward, sled at its REARMOST position.
  There the sled stops moving backward and starts moving forward -> velocity v = 0, NOT a = 0.
- Detection (`detect_imu_event` in `event_detection/imu.py`):
  1. remove the offset of ax (mean of the rest phase, `IMU_REST_DURATION_S`)
  2. the final pull = the largest forward acceleration after smoothing over `IMU_PULL_SMOOTH_S` = 0.10 s
     (it must lie after the rest phase); no integration is needed for this step
  3. forward velocity v = integral of ax from the start of the recording UP TO the pull, slow drift removed
     with a high-pass filter (`IMU_VELOCITY_HIGHPASS_HZ` = 0.05 Hz, forward and backward)
  4. event = last change of v from - to + before the pull, if the sled really moved backward before it
     and forward after it (`IMU_EVENT_MIN_BACK_SPEED_MS` / `IMU_EVENT_MIN_FWD_SPEED_MS` = 0.15 m/s, searched
     within `IMU_EVENT_WINDOW_S` = 1.5 s)
  5. exact time by linear interpolation between the two samples
  - The velocity AFTER the pull is not used for the event. For the synchronization (`refine_offset`,
    `check_synchronization`) the IMU velocity is `forward_velocity` (whole recording, same high-pass filter);
    the key figures use the same `forward_velocity` (see "Key figures").
  - In the video (`event_detection/video.py`) the final pull starts when the velocity reaches 90 % of its
    maximum, and the event is the last pronounced minimum of x(t) before it.
- In the ax plot the event lies in the rising POSITIVE part before the ax peak (sled is braked at the back).
  The zero crossing of ax before the peak is the fastest BACKWARD movement (0.65–1.14 s earlier in test_7,
  test_9, test_11), the ax peak itself is during the pull (0.34–0.80 s later) -> neither of them is the
  maximum extension.
- Reliability:
  - found in test_7, test_9 and test_11 (the recordings used as examples in this README)
  - v comes from integrating ax, so a small offset error makes v drift and shifts the zero crossing.
    Example: rest phase 0.5 s instead of 1.0 s moves the event in test_7 by 0.35 s (test_9, test_11: at most 0.01 s).
    -> the sled must really be at rest at the beginning, and the time to the event should be short
  - the 5 Hz low-pass filter smooths the curve but, with filtfilt, does not shift it in time
  - the video minimum of x(t) does not need integration and is the more robust reference;
    `synchronization.py` compares both signals and warns if they do not match

## Video and synchronisation
- Two different ArUco markers of the SAME size (`MARKER_LENGTH_M`) are glued to the sled, a fixed distance apart:
  A = `marker_42.png` (ID 42, dictionary DICT_6X6_250), B = `marker.png` (ID 100, dictionary DICT_ARUCO_ORIGINAL).
  If one is covered, the other one still gives the position. Camera: side view, looking perpendicular at the sled.
  The two images come from different dictionaries, so the video is searched once per dictionary
  (`MARKER_B_DICTIONARY`, `MARKER_B_ID` in `config.py`).
- `track_video` finds A and B in each frame and tells them apart by their ID. Sled position = position of A;
  only B seen: position of B minus the distance A -> B (measured from the frames where both are seen, or
  `MARKER_B_OFFSET_M`); both seen: average.
- If the detector misses a marker: 2nd try with more contrast, then optical flow from the last known
  position (up to `VIDEO_MAX_TRACK_S`), then interpolation of gaps <= `VIDEO_MAX_GAP_S`. Longer gaps stay NaN
  and are listed in `video["missing_intervals"]` and in a warning.
- Speed: the video is read once; the markers are searched in a smaller picture (`VIDEO_MAX_DETECT_WIDTH`) and,
  once found, only in the area around them (`VIDEO_SEARCH_MARGIN`; the whole picture every
  `VIDEO_FULL_SEARCH_EVERY` frames). Do not make the ArUco detector search more thresholds - it gets 3-4x slower.
  A followed marker must still look like a marker (`VIDEO_TRACK_MIN_CONTRAST`), otherwise it is declared lost.
- Check the detection yourself: `track_video(path, debug_video_path="debug.mp4")` writes a video with the
  markers drawn in (green = detected, orange = optical flow, red text = nothing found).
- Pixels -> metres: marker size in config.py / median marker size in pixels (measure the printed markers!).
- **Synchronisation event = maximum extension = REARMOST position of the sled (velocity = 0)**, found in both signals:
  - video: minimum of x(t) before the final pull (`event_detection/video.py`)
  - IMU: forward velocity (integral of a_x up to the pull, slow drift removed with a high-pass filter
    `IMU_VELOCITY_HIGHPASS_HZ`) changes from backward to forward before the pull (`detect_imu_event` in
    `event_detection/imu.py`, see the steps above)
  - NOT the biggest forward acceleration (`detect_imu_peak` in `imu.py`): that comes later, during the pull.
- `synchronize(video, imu)`: t_sync = t - t_event for both, offset = t_imu_event - t_video_event.
  The offset is then refined by matching the video and IMU velocity in the seconds before the event
  (`refine_offset`). The sync check (`check_synchronization`) compares the video velocity with the
  IMU velocity over the whole movement and warns if they do not match.
  The offset is the difference between the two clocks. The recordings start independently, there is no
  common trigger, so the offset can be several seconds. It is not a quality measure; the quality is shown
  by the sync check (correlation and remaining shift).
- Both markers should be visible together for a few frames (`VIDEO_MIN_PAIR_FRAMES`), e.g. at the start while
  the sled is at rest. The IMU recording must start with the sled at rest (`IMU_REST_DURATION_S`).

## GUI
- Built with the building blocks of lecture notebook `02_Tkinter_GUI.ipynb` (tk.Tk, Buttons, StringVar /
  BooleanVar, matplotlib in Tkinter, ttk.Notebook, filedialog).
- Loading (video tracking, IMU filtering), synchronization and the sync check go through `gui/data_sources.py`,
  and the GUI works with the types of `models.py`. `gui/analysis.py` and `gui/report.py` additionally use the IMU
  functions of `event_detection/imu.py` directly (forward acceleration, event and peak times, maximum). The GUI
  does not judge the synchronization itself: the sync check label only shows the result of
  `check_synchronization`.
- Time axis of the Measurement tab: starts at 0 shortly before the sled moves (`movement_time_range`);
  t₀ (maximum extension) is the red dashed line. The Analysis tab uses the synchronized time (t₀ = 0),
  the Comparison tab as well (plots 0 … 4 s after t₀).
- Acceleration phase in the analysis = from t₀ until a_x falls below 0 after its peak
  (end of the pull as the sled feels it; hands and handles are not measured), see "Key figures".
- Saved measurement (`results/<name>_<YYYY-MM-DD_HH-MM-SS>/`, created with `exist_ok=False`, so an older
  measurement is never overwritten): `report.pdf` (see "PDF report"), `data.npz` (all signals, markers with
  `t_sync` and `label`, event times, info) and `video.<ext>`, an unchanged copy of the video.
  A damaged `data.npz` gives the message "Saved measurement is damaged: <folder>/data.npz".

## Known limitations

- There is no common clock or hardware trigger. The synchronisation relies on finding the maximum
  extension t₀ in both signals.
- The videos have about 30 fps (29.7–30.1 fps in `data/video/`), so one frame is about 33 ms. The sync check
  searches the best shift in steps of one video frame: a best shift of −0.03 s (test_7) is one frame, i.e.
  at the resolution limit. If a video file reports no frame rate, `VIDEO_FALLBACK_FPS` = 60 (`config.py`) is
  used, which does not match these videos.
- The forward acceleration only removes the mean of the rest phase (`forward_acceleration`); gravity that
  leaks into a_x when the sled tilts during the start is not corrected. Our own rough estimate (not part of
  the code; from the raw Euler angles of the Xsens file, assuming `Euler_Y` is the pitch angle, as
  g·Δsin(pitch) within 0–4 s after t₀) gives up to about 0.05 m/s² (test_11), 0.21 m/s² (test_9) and
  0.31 m/s² (test_7).
- The IMU velocity of the key figures is `forward_velocity`: its high-pass filter against drift
  (`IMU_VELOCITY_HIGHPASS_HZ` in `config.py`) also changes slow parts of the movement. In test_7, test_9 and
  test_11 its values after t₀ are 0.07–0.25 m/s lower than a plain integral of a_x from t₀ with v(t₀) = 0, and
  it is not 0 at t₀. It is only shown up to `IMU_VELOCITY_S` = 2.0 s (`gui/analysis.py`, `analyze_start`).
- The maximum forward acceleration is taken over the whole IMU recording; it only belongs to the start pull
  if the recording contains nothing else with a larger forward acceleration.
- The sync check checks the consistency of video and IMU, it is not an independent validation: the offset was
  already refined by matching the same velocities (`refine_offset`), and `check_synchronization` compares
  them again (`synchronization.py`).
- Earlier recordings, made with a different setup, show synchronisation errors: the app shows a sync check
  warning for them, and their key figures should not be trusted. The more recent recordings pass the sync
  check and are the ones used for the examples in this README.
- Saved runs are snapshots: a run saved with an older tracking version can differ slightly from a fresh
  computation of the same recording (e.g. test_7: sync check correlation 0.96 for the run saved on
  2026-11-27, 0.97 when computed again).
- Loading a raw IMU recording rewrites `data/imu/<name>_filtered.csv` (`load_imu` → `filter_imu_csv(save=True)`).
  These files are in git, so they show up as changed after loading (only rounding differences).
- The tracking loses the markers when the sled moves fast (motion blur). Lost frames are bridged by optical
  flow for at most `VIDEO_MAX_TRACK_S` = 0.3 s and by linear interpolation of gaps up to `VIDEO_MAX_GAP_S` = 0.2 s;
  longer gaps stay empty.
- The camera measures only in 2D from the side: x (forward) and y (up) in the image plane
  (`video_tracking.track_video`, `x = (x_filled - x0) * metres_per_pixel * forward_sign`).
- The scale comes from the marker size: `metres_per_pixel = MARKER_LENGTH_M / median_side`
  (`video_tracking.py`). If the markers are not perpendicular to the camera (perspective), the scale is wrong.
- Tracking outliers after the sled has left the picture can stay undetected: `find_tracking_jumps`
  (`gui/analysis.py`) only checks steps across gaps of at most 0.3 s.
- The key figures depend on the filtering (5 Hz low-pass, `imu_processing.filter_imu_csv`) and on the
  thresholds: a_x < 0 for the end of the acceleration phase, `PULL_START_THRESHOLD_MS2` = 0.2 m/s² for the
  start of the pull (`gui/analysis.py`).
- Pose estimation (optional part of the task) is not implemented.

## Use of AI tools

TODO: state whether AI coding tools were used, according to the course rules (which tools, for what, and
what the team checked itself).

## References

- Lecture notebooks: `notebooks/lecture/00_Colored_Marker_Tracking.ipynb`,
  `notebooks/lecture/01_ArUco_Marker_Tracking.ipynb`, `notebooks/lecture/02_Tkinter_GUI.ipynb`
- Libraries (`requirements.txt`): OpenCV (`opencv-python`, ArUco module `cv2.aruco`), numpy, pandas, scipy,
  matplotlib, pillow; Tkinter (Python standard library)
- Xsens DOT User Manual: https://www.xsens.com/hubfs/Downloads/Manuals/Xsens%20DOT%20User%20Manual.pdf

## Open points

- `IMU_COLUMNS` and `IMU_TIME_TO_SECONDS` in `config.py` are not used anywhere: `imu_processing.py` has the
  Xsens DOT column names and the time factor 1e-6 built in. Changing them in `config.py` has no effect.