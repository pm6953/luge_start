# luge_start

Measurement of the luge start with a camera with ArUco markers and an IMU,
synchronisation of both measurements and a Tkinter GUI that shows, analyses, compares
and saves the measurement.

## Quick start guide

Needs Git and Python 3.11 with Tkinter. Example data is in the repository.

1. Clone the repository and open it in VS Code:
   ```bash
   git clone <repository-url> luge_start
   code luge_start
   ```
2. In the VS Code terminal, create a virtual environment and install the packages:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
   In VS Code, select the `.venv` interpreter (Ctrl+Shift+P, "Python: Select Interpreter").
3. Start the GUI:
   ```bash
   python main.py
   ```
4. In the Recording list choose e.g. `test_7` and press Load data. The markers are tracked (progress in the
   status line), then video and IMU are synchronized. The Measurement tab shows video and IMU signals,
   the Analysis tab the key figures. Save measurement writes the PDF report to `results/`.

No configuration is needed, the defaults are in `luge_analysis/config.py`. They expect two printed ArUco
markers on the sled (A: 6x6, ID 42; B: ID 100; 0.11 m), as in the example videos.

Example recordings are `data/video/test_N.mp4` with `data/imu/test_N.csv` for N = 1, 2, 4, 5, 6, 7, 8, 9,
11, 13, 14. For your own recording, put a video and an IMU CSV with the same name into those folders.
It shows up when you open the Recording list.

## Environment setup

Tested with Python 3.11 on Windows. The GUI needs Tkinter. The python.org installer for Windows includes it
(option "tcl/tk and IDLE", on by default). The install commands are in the Quick start above.

`requirements.txt` installs opencv-python (>= 4.7, < 5; `cv2.aruco.ArucoDetector` needs 4.7), numpy (< 3),
pandas (< 4), scipy (< 2), matplotlib (< 4) and pillow (< 13, video picture in the GUI). The upper bounds
are the next major versions, which were not tested. The tested versions are in the first lines of
`requirements.txt`.

Problems on Windows:
- PowerShell refuses to run `activate` (execution policy): use `.venv\Scripts\activate.bat` in cmd, or run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` in PowerShell.
- `python` opens the Microsoft Store: use the Python launcher, `py -3.11 -m venv .venv`.

## Usage

```bash
python main.py
```

1. Put a video and an IMU file with the same name into `data/video/` and `data/imu/`, e.g. `test_7.mp4` and
   `test_7.csv` (upper and lower case do not matter). Or record a new video with Live recording: the markers
   are shown live, and the video is saved as `data/video/<name>.mp4` with the measured frame rate.
2. Choose the recording in the Recording list and press Load data, or open single files with Open video and
   Open IMU CSV. The markers are tracked (progress in the status line), then video and IMU are synchronized.
3. Measurement tab: video, camera position x, y [m], acceleration a_x, a_y, a_z [m/s²] and angular velocity
   ω_x, ω_y, ω_z [°/s] on one time axis. All signals are shown; the checkboxes above the plots hide single
   signals or whole plots. The red line t₀ is the maximum extension, where video and IMU are aligned. Play,
   the slider and a click in a plot move video and cursor together. Add marker marks a moment. The sync check
   shows whether video and IMU fit together.
4. Analysis tab: the key figures (see "Key figures"), a video player and plots of the IMU velocity, the
   position x (video) and the forward acceleration.
5. Comparison tab: two runs side by side (see "Comparison tab").
6. Save measurement writes one folder per measurement to `results/`: `report.pdf` (see "PDF report"),
   `data.npz` (signals and markers) and a copy of the video. It appears as `[saved] ...` in the Recording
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
    experiments/              empty, so not in git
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
| `luge_analysis/imu_processing.py` | reads the Xsens DOT CSV, time axis in s, 5 Hz low-pass filter → t, ax, ay, az, gx, gy, gz |
| `luge_analysis/event_detection/video.py` | maximum extension in the video signal |
| `luge_analysis/event_detection/imu.py` | maximum extension in the IMU signal; maximum forward acceleration (value and time) |
| `luge_analysis/event_detection/__init__.py` | passes both event functions on |
| `luge_analysis/synchronization.py` | synchronisation of both measurements + sync check |
| `luge_analysis/gui/app.py` | main window: Recording list, Load data, Save measurement, tabs, status line |
| `luge_analysis/gui/measurement_tab.py` | Measurement tab: video, synchronized plots, markers, sync check, explanation of t₀ |
| `luge_analysis/gui/analysis_tab.py` | Analysis tab: video player, key figures table, plots of IMU velocity, position x and forward acceleration |
| `luge_analysis/gui/comparison_tab.py` | Comparison tab: two runs with videos, overlay plot and comparison table; data for the PDF comparison page |
| `luge_analysis/gui/live_recording.py` | Live recording window: camera picture with live marker check, record button |
| `luge_analysis/gui/widgets.py` | video player, time slider, plots, cursor |
| `luge_analysis/gui/data_sources.py` | how the GUI calls loading (video tracking, IMU filtering), synchronization and the sync check |
| `luge_analysis/gui/analysis.py` | the 8 key figures (see "Key figures") and the tracking-jump check; calls `event_detection/imu.py` directly |
| `luge_analysis/gui/storage.py` | Save measurement: report.pdf, data.npz and a video copy per measurement in `results/`; loads them again |
| `luge_analysis/gui/report.py` | report.pdf of a saved measurement (with the optional comparison page); plot drawing shared with the GUI |
| `.gitignore` | `results/` (video copies are too big for git) and `desktop.ini` |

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

- Set `MARKER_LENGTH_M` in `config.py` to the size of your printed marker (see "Marker size").
- The IMU file must be an Xsens DOT CSV export. `imu_processing.read_xsens_csv` looks for the header line
  starting with `PacketCounter` and uses `SampleTimeFine` (µs, converted with the fixed factor 1e-6),
  `Acc_X/Y/Z` and `Gyr_X/Y/Z`. The columns `Euler_X/Y/Z` must be present; they are dropped.
  `IMU_COLUMNS` and `IMU_TIME_TO_SECONDS` in `config.py` are not used by the code (see "Open points").
- Set `IMU_FORWARD_AXIS` and `IMU_FORWARD_SIGN` to match how the IMU is mounted.
- The IMU recording must start with the sled at rest for at least `IMU_REST_DURATION_S` = 1.0 s. The mean
  acceleration of this phase is subtracted as offset.

## Marker size

`MARKER_LENGTH_M = 0.11` is the side length of the black square in metres, the same for both markers. It was
measured with a ruler.

The value converts pixels into metres (metres per pixel = `MARKER_LENGTH_M` / median marker size in pixels).
Every position, every velocity and the depth of the extension scale with it.

## Key figures

The key figures appear in the Analysis tab, the Comparison tab and `report.pdf` (`gui/analysis.py`,
`analyze_start` and `key_figure_groups`). The time axis is the synchronized time, with t₀ = 0 at the maximum
extension. a_x is the forward acceleration as loaded (5 Hz low-pass, rest offset removed), without extra
smoothing. The IMU velocity is `forward_velocity` from `event_detection/imu.py`: the integral of a_x over the
whole recording, with slow drift removed by a high-pass filter. It is used unchanged and shown from t₀ up to
"–" means no data. The synchronization (`refine_offset`, `check_synchronization`) uses the same IMU velocity.

There are 8 key figures in 3 groups:

| Group | Key figure | Definition | Source |
|---|---|---|---|
| Result of the start | Maximum forward acceleration [m/s²] | highest forward acceleration a_x over the whole IMU recording (rest offset removed, 5 Hz low-pass); value from `max_forward_acceleration`, time from `detect_imu_peak` (both `event_detection/imu.py`). Assumes the recording contains only the start, so the maximum belongs to the start pull (0.34–0.80 s after t₀ in test_7, test_9 and test_11) | IMU |
| | Max velocity (end of the acceleration phase) [m/s, km/h] | IMU velocity at the end of the acceleration phase | IMU |
| | Velocity 0.5 s after t₀ [m/s] | IMU velocity 0.5 s after t₀ (`VELOCITY_AFTER_T0_S` = (0.5, 1.0)). If the acceleration phase is shorter, the value lies after its end (test_7: 0.61 s) | IMU |
| | Velocity 1.0 s after t₀ [m/s] | IMU velocity 1.0 s after t₀ (as above) | IMU |
| | Mean acceleration of the phase [m/s²] | (max velocity − IMU velocity at t₀) / duration of the acceleration phase | IMU |
| Timing | Duration of the acceleration phase (t₀ until a_x < 0) [s] | from t₀ to the first zero crossing of a_x (from ≥ 0 to < 0) after the a_x peak; this peak is the largest a_x between t = −1 s and `SEARCH_AFTER_S` = 4.0 s (`find_acceleration_end`) | IMU |
| | Start of the pull relative to t₀ (negative = before t₀) [s] | start of the connected part with a_x > `PULL_START_THRESHOLD_MS2` = 0.2 m/s² that contains t₀. "–" if a_x ≤ 0.2 at t₀ or if that part starts at the beginning of the recording (`find_pull_start`) | IMU |
| Compression (at t₀) | Depth of the max extension (behind start) [m] | distance of the position x at t₀ behind the start position x = 0 | video |

A warning row appears above the table if the video position jumps faster than `JUMP_SPEED_MS` = 8 m/s between
two positions less than 0.3 s apart (`find_tracking_jumps`).

Values of the example recordings in this README, computed with the current code:

| Recording | Maximum forward acceleration | its time after t₀ | Sync check: correlation, best shift |
|---|---|---|---|
| test_7 | 3.22 m/s² | 0.34 s | 0.97, −0.03 s |
| test_9 | 1.47 m/s² | 0.80 s | 0.97, +0.00 s |
| test_11 | 1.95 m/s² | 0.43 s | 0.97, +0.00 s |

## Comparison tab

Compares two runs: A (blue, solid line, ○ maximum) and B (orange, dashed line, □ maximum).

- Both lists offer `[saved] ...` (a saved measurement from `results/`), `[current] <name>` (the measurement
  loaded in the Measurement tab) and `[recording] ...` (video and IMU file from `data/`).
- Choosing an entry only selects it ("not loaded - press Load"). The Load button next to the list loads it.
  A and B are independent. A `[recording]` needs the video tracking first, which takes about 4–14 s
  (measured: test_11 about 4 s, test_7 about 10–12 s, test_9 about 14 s). It runs in the background
  ("computing…" in that run's video panel and table column). Pressing Load again on that side stops it and
  loads the newly selected run. Computed runs are kept until Refresh.
- Both runs are aligned at t₀ (the synchronized time of each run). The two videos sit side by side with one
  shared Play button and slider, and both show the frame at the same t_sync. The slider covers the time where
  both runs have data, at most −3 … 4 s.
- One overlay plot shows the forward acceleration a_x and the IMU velocity of both runs over 0 … 4 s after t₀
  (`COMPARISON_X_MIN_S`, `COMPARISON_X_MAX_S` in `gui/report.py`), with the t₀ line, the maximum markers and a
  cursor line.
- One table lists Quantity, Run A, Run B and Difference (B − A) for the key figures that both runs have, the
  same as in the Analysis tab. A note below the table says that both runs are aligned at t₀ and that small
  differences can lie within the measurement error.

## PDF report

`report.pdf` of a saved measurement (`gui/report.py`, `write_report`) has these parts:

1. Overview: files, event times, sync check, key figures table, markers.
2. Signals as in the Measurement tab (the plots and signals that were switched on when saving).
3. Analysis plots as in the Analysis tab.
4. Video frames at t₀ and at every marker (only if the video copy exists).
5. Comparison (optional), controlled by the checkbox "Add comparison to the PDF when saving" in the Comparison
   tab. When it is on, the two runs loaded in the Comparison tab are added, whatever their source (`[saved]`,
   `[current]`, `[recording]`) and whichever measurement is saved. Both must be loaded (none computing or
   failed), otherwise the app says why the page is missing. The page shows the run names, their sync checks,
   the overlay plot, the comparison table and the date of the comparison. It is a snapshot from the time of
   saving. The compared runs are not stored in `data.npz`, so the comparison cannot be rebuilt from the saved
   folder.

## IMU: notes and answers
*These are the first notes and answers, written before the measurements. Where they differ from the current
code, a note after them says so.*

- Terminology: the team reads "alpha" in the task as the linear acceleration (a_x, a_y, a_z). The angular
  velocity is ω (ω_x, ω_y, ω_z).
- The IMU is fixed to the centre of the luge.
- Orientation (right-hand rule):
  - x-axis: forward in travel direction
  - y-axis: to the left
  - z-axis: up
- Expected accelerations (initial estimate before the measurements; the values for x are an AI guess):
  - z = +9.81 m/s²
  - y = ±0
  - x = 0 at rest; about ±5–6 m/s² during the backward and forward movement; 8–9 m/s² at the release from the
    maximum extension
  - *Note: the measured maximum forward acceleration (rest offset removed, 5 Hz low-pass) is 3.22 m/s² in
    test_7, 1.47 m/s² in test_9 and 1.95 m/s² in test_11, much lower than the initial estimate.*
- 6 channels: ax, ay, az, ωx, ωy, ωz. ax is the most important.

### CSV file (Xsens DOT)
Xsens DOT manual: https://www.xsens.com/hubfs/Downloads/Manuals/Xsens%20DOT%20User%20Manual.pdf
- Sensor: Xsens DOT, recording mode at 60 Hz (range ±16 g, ±2000 °/s, so no clipping is expected).
- Columns used: SampleTimeFine (time), Acc_X/Y/Z [m/s²], Gyr_X/Y/Z. Everything else (Euler, quaternions,
  FreeAcc, magnetometer) is ignored.
- Time: SampleTimeFine in µs, so IMU_TIME_TO_SECONDS = 1e-6.
  - *Note: `IMU_TIME_TO_SECONDS` in `config.py` is not used. The factor 1e-6 is built into
    `imu_processing.filter_imu_csv` (see "Open points").*
- Gyro unit: °/s (Xsens DOT "rate quantities" export, confirmed by the manual and the test data). The code
  does no conversion. `read_xsens_csv` skips the metadata lines above the header.
  - Measured in test_7, test_9 and test_11: at rest (the first `IMU_REST_DURATION_S` = 1.0 s) the mean |ω| per
    axis is 0.4–2.6 °/s. The maximum over the recording is 6.7 °/s (test_11), 21.0 °/s (test_9) and
    43.0 °/s (test_7).

### Drift and noise
- Low-pass filter: Butterworth with a cutoff of around 10–20 Hz.
  - *Note: the code uses 5 Hz: `cutoff_hz=5` (4th order, `filtfilt`) in `imu_processing.filter_imu_csv`.*
- Use filtfilt.

### How do you detect the maximum extension, and how reliable is it?
- The maximum extension is the end of the compression: arms fully stretched forward, sled at its rearmost
  position. There the sled stops moving backward and starts moving forward, so the velocity is v = 0, not
  a = 0.
- Detection (`detect_imu_event` in `event_detection/imu.py`):
  1. Remove the offset of ax (mean of the rest phase, `IMU_REST_DURATION_S`).
  2. The final pull is the largest forward acceleration after smoothing over `IMU_PULL_SMOOTH_S` = 0.10 s. It
     must lie after the rest phase. No integration is needed for this step.
  3. The forward velocity v is the integral of ax from the start of the recording up to the pull, with slow
     drift removed by a high-pass filter (`IMU_VELOCITY_HIGHPASS_HZ` = 0.05 Hz, forward and backward).
  4. The event is the last change of v from - to + before the pull, if the sled really moved backward before
     it and forward after it (`IMU_EVENT_MIN_BACK_SPEED_MS` and `IMU_EVENT_MIN_FWD_SPEED_MS` = 0.15 m/s,
     searched within `IMU_EVENT_WINDOW_S` = 1.5 s).
  5. The exact time comes from linear interpolation between the two samples.
  - The velocity after the pull is not used for the event. The synchronization (`refine_offset`,
    `check_synchronization`) and the key figures use `forward_velocity` (whole recording, same high-pass
    filter, see "Key figures").
  - In the video (`event_detection/video.py`) the final pull starts when the velocity reaches 90 % of its
    maximum. The event is the last pronounced minimum of x(t) before it.
- In the ax plot the event lies in the rising positive part before the ax peak (the sled is braked at the
  back). The zero crossing of ax before the peak is the fastest backward movement (0.65–1.14 s earlier in
  test_7, test_9, test_11). The ax peak itself is during the pull (0.34–0.80 s later). Neither is the maximum
  extension.
- Reliability:
  - The event was found in test_7, test_9 and test_11 (the example recordings in this README).
  - v comes from integrating ax, so a small offset error makes v drift and shifts the zero crossing. Example:
    a rest phase of 0.5 s instead of 1.0 s moves the event in test_7 by 0.35 s (test_9, test_11: at most
    0.01 s). So the sled must really be at rest at the beginning, and the time to the event should be short.
  - The 5 Hz low-pass filter smooths the curve but does not shift it in time, because it uses filtfilt.
  - The video minimum of x(t) needs no integration and is the more robust reference. `synchronization.py`
    compares both signals and warns if they do not match.

## Video and synchronisation
- Two different ArUco markers of the same size (`MARKER_LENGTH_M`) are glued to the sled, a fixed distance
  apart: A = `marker_42.png` (ID 42, dictionary DICT_6X6_250) and B = `marker.png` (ID 100, dictionary
  DICT_ARUCO_ORIGINAL). If one is covered, the other still gives the position. The camera looks from the side,
  perpendicular to the sled. The two images come from different dictionaries, so the video is searched once
  per dictionary (`MARKER_B_DICTIONARY`, `MARKER_B_ID` in `config.py`).
- `track_video` finds A and B in each frame and tells them apart by their ID. The sled position is the
  position of A. If only B is seen, it is the position of B minus the distance A -> B (measured from the frames
  where both are seen, or `MARKER_B_OFFSET_M`). If both are seen, it is the average.
- If the detector misses a marker, `track_video` tries again with more contrast, then follows the last known
  position by optical flow (up to `VIDEO_MAX_TRACK_S`), then interpolates gaps <= `VIDEO_MAX_GAP_S`. Longer gaps
  stay NaN and are listed in `video["missing_intervals"]` and in a warning.
- Speed: the video is read once. The markers are searched in a smaller picture (`VIDEO_MAX_DETECT_WIDTH`) and,
  once found, only in the area around them (`VIDEO_SEARCH_MARGIN`), with a search of the whole picture every
  `VIDEO_FULL_SEARCH_EVERY` frames. Do not make the ArUco detector search more thresholds, it gets 3-4x
  slower. A followed marker must still look like a marker (`VIDEO_TRACK_MIN_CONTRAST`), otherwise it counts as
  lost.
- To check the detection, call `track_video(path, debug_video_path="debug.mp4")`. It writes a video with the
  markers drawn in (green = detected, orange = optical flow, red text = nothing found).
- Pixels to metres: marker size in `config.py` / median marker size in pixels. Measure the printed markers.
- The synchronisation event is the maximum extension, the rearmost position of the sled (velocity = 0). It is
  found in both signals:
  - video: minimum of x(t) before the final pull (`event_detection/video.py`)
  - IMU: the forward velocity (integral of a_x up to the pull, slow drift removed with a high-pass filter,
    `IMU_VELOCITY_HIGHPASS_HZ`) changes from backward to forward before the pull (`detect_imu_event` in
    `event_detection/imu.py`, see the steps above)
  - It is not the biggest forward acceleration (`detect_imu_peak` in `imu.py`), which comes later, during the
    pull.
- `synchronize(video, imu)` sets t_sync = t - t_event for both signals and offset = t_imu_event - t_video_event.
  `refine_offset` then adjusts the offset by matching the video and IMU velocity in the seconds before the
  event. The sync check (`check_synchronization`) compares the video velocity with the IMU velocity over the
  whole movement and warns if they do not match. The offset is the difference between the two clocks. The
  recordings start independently and there is no common trigger, so the offset can be several seconds. It does
  not measure quality. The sync check does, with the correlation and the remaining shift.
- Both markers should be visible together for a few frames (`VIDEO_MIN_PAIR_FRAMES`), for example at the
  start while the sled is at rest. The IMU recording must start with the sled at rest (`IMU_REST_DURATION_S`).

## GUI
- Built with the building blocks of lecture notebook `02_Tkinter_GUI.ipynb`: tk.Tk, Buttons, StringVar and
  BooleanVar, matplotlib in Tkinter, ttk.Notebook, filedialog.
- Loading (video tracking, IMU filtering), synchronization and the sync check go through `gui/data_sources.py`,
  and the GUI works with the types of `models.py`. `gui/analysis.py` and `gui/report.py` also call the IMU
  functions of `event_detection/imu.py` directly (forward acceleration, event and peak times, maximum). The GUI
  does not judge the synchronization itself. The sync check label only shows the result of
  `check_synchronization`.
- The time axis of the Measurement tab starts at 0 shortly before the sled moves (`movement_time_range`). t₀
  (maximum extension) is the red dashed line. The Analysis tab and the Comparison tab use the synchronized time
  (t₀ = 0); the Comparison plots cover 0 … 4 s after t₀.
- The acceleration phase in the analysis runs from t₀ until a_x falls below 0 after its peak. This is the end
  of the pull as the sled feels it. Hands and handles are not measured. See "Key figures".
- A saved measurement goes to `results/<name>_<YYYY-MM-DD_HH-MM-SS>/`. The folder is created with
  `exist_ok=False`, so an older measurement is never overwritten. It contains `report.pdf` (see "PDF report"),
  `data.npz` (all signals, markers with `t_sync` and `label`, event times, info) and `video.<ext>`, an
  unchanged copy of the video. A damaged `data.npz` gives the message "Saved measurement is damaged:
  <folder>/data.npz".

## Known limitations

- There is no common clock or hardware trigger. The synchronisation relies on finding the maximum extension
  t₀ in both signals.
- The videos have about 30 fps (29.7–30.1 fps in `data/video/`), so one frame is about 33 ms. The sync check
  searches the best shift in steps of one video frame. A best shift of −0.03 s (test_7) is one frame, the
  resolution limit. If a video file reports no frame rate, `VIDEO_FALLBACK_FPS` = 60 (`config.py`) is used,
  which does not match these videos.
- The forward acceleration only removes the mean of the rest phase (`forward_acceleration`). Gravity that
  leaks into a_x when the sled tilts during the start is not corrected. Our own rough estimate is not part of
  the code. It uses the raw Euler angles of the Xsens file, assumes `Euler_Y` is the pitch angle, and takes
  g·Δsin(pitch) within 0–4 s after t₀. It gives up to about 0.05 m/s² (test_11), 0.21 m/s² (test_9) and
  0.31 m/s² (test_7).
- The IMU velocity of the key figures is `forward_velocity`. Its high-pass filter against drift
  (`IMU_VELOCITY_HIGHPASS_HZ` in `config.py`) also changes slow parts of the movement. In test_7, test_9 and
  test_11 its values after t₀ are 0.07–0.25 m/s lower than a plain integral of a_x from t₀ with v(t₀) = 0,
  and it is not 0 at t₀.
- The maximum forward acceleration is taken over the whole IMU recording. It only belongs to the start pull
  if nothing else in the recording has a larger forward acceleration.
- The sync check tests the consistency of video and IMU. It is not an independent validation: the offset was
  already refined by matching the same velocities (`refine_offset`), and `check_synchronization` compares
  them again (`synchronization.py`).
- Earlier recordings, made with a different setup, show synchronisation errors. The app shows a sync check
  warning for them, and their key figures should not be trusted. The more recent recordings pass the sync
  check and are the examples in this README.
- Saved runs are snapshots. A run saved with an older tracking version can differ slightly from a fresh
  computation of the same recording (test_7: sync check correlation 0.96 for the run saved on 2026-11-27,
  0.97 when computed again).
- Loading a raw IMU recording rewrites `data/imu/<name>_filtered.csv` (`load_imu` → `filter_imu_csv(save=True)`).
  These files are in git, so they show up as changed after loading (only rounding differences).
- The tracking loses the markers when the sled moves fast (motion blur). Optical flow bridges lost frames for
  at most `VIDEO_MAX_TRACK_S` = 0.3 s, and linear interpolation bridges gaps up to `VIDEO_MAX_GAP_S` = 0.2 s.
  Longer gaps stay empty.
- The camera measures only in 2D from the side: x (forward) and y (up) in the image plane
  (`video_tracking.track_video`, `x = (x_filled - x0) * metres_per_pixel * forward_sign`).
- The scale comes from the marker size: `metres_per_pixel = MARKER_LENGTH_M / median_side`
  (`video_tracking.py`). If the markers are not perpendicular to the camera, the perspective makes the scale
  wrong.
- Tracking outliers after the sled has left the picture can stay undetected. `find_tracking_jumps`
  (`gui/analysis.py`) only checks steps across gaps of at most 0.3 s.
- The key figures depend on the filtering (5 Hz low-pass, `imu_processing.filter_imu_csv`) and on the
  thresholds: a_x < 0 for the end of the acceleration phase and `PULL_START_THRESHOLD_MS2` = 0.2 m/s² for the
  start of the pull (`gui/analysis.py`).
- Pose estimation (an optional part of the task) is not implemented.

## Use of AI tools

- Tools: Claude Code with the models Claude Sonnet and Claude Opus.
- Used for: help during the implementation, help in understanding the code, and keeping the structure of the project. Support in creating the README.
- The first estimate of the x accelerations in "IMU: notes and answers" came from Claude Opus. It is marked there as a guess, the real measured values are much lower.


## References

- Lecture notebooks: `notebooks/lecture/00_Colored_Marker_Tracking.ipynb`,
  `notebooks/lecture/01_ArUco_Marker_Tracking.ipynb`, `notebooks/lecture/02_Tkinter_GUI.ipynb`
- Libraries (`requirements.txt`): OpenCV (`opencv-python`, ArUco module `cv2.aruco`), numpy, pandas, scipy,
  matplotlib and pillow. Tkinter is part of the Python standard library.
- Xsens DOT User Manual: https://www.xsens.com/hubfs/Downloads/Manuals/Xsens%20DOT%20User%20Manual.pdf

## Open points

- `IMU_COLUMNS` and `IMU_TIME_TO_SECONDS` in `config.py` are not used anywhere. `imu_processing.py` has the
  Xsens DOT column names and the time factor 1e-6 built in, so changing them in `config.py` has no effect.
