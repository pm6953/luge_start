# luge_start

Measurement of the luge start movement with a **camera + ArUco marker** and an **IMU**,
time synchronisation of both measurements and a **Tkinter GUI**.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py                                   # GUI (open files via buttons / File menu)
python main.py --demo                            # generate synthetic test data and show it
python main.py --video run.mp4 --imu run.csv     # GUI with these files
python main.py --video run.mp4 --imu run.csv --no-gui --out synced.csv   # console only
python main.py --demo --no-gui                   # console test incl. error vs. ground truth
```

Options: `--axis ax|ay|az` (IMU axis pointing forward), `--invert`, `--xcorr`.

## Pipeline

| Step | Module | What happens |
|------|--------|--------------|
| 1 | `video_tracking.py` | ArUco marker ID 42 (`DICT_6X6_250`) is detected in every frame → x, y in pixel → metres (known marker size) → smoothed position, velocity, acceleration |
| 2 | `event_detection.py` | **Video:** maximum extension = rearmost sled position before the pull (minimum of x) |
| 3 | `imu_processing.py` | CSV loaded (columns + units detected automatically), resampled, low-pass filtered, rest offset removed |
| 4 | `event_detection.py` | **IMU:** forward acceleration integrated → velocity; max extension = last zero crossing (− → +) of the velocity before the pull acceleration peak |
| 5 | `synchronization.py` | `offset = t_imu_event − t_video_event`; optional refinement by cross-correlation of video and IMU acceleration; common time axis with `t = 0` at max extension |
| 6 | `gui.py` | Tabs **Measurement** (synchronised signals + video), **Signals & events**, **Results**; export of the synchronised CSV |

All tunable parameters (marker size, filter cut-off, IMU forward axis, column names …) are in
`luge_analysis/config.py`.

## Requirements for the recording

* Camera looks **from the side** onto the sled, does not move, marker clearly visible
  (white border around the marker!).
* Enter the real printed marker side length in `config.MARKER_LENGTH_M`.
* The IMU recording must **start with the sled at rest** (≥ 0.5 s).
* IMU CSV: one file with a time column and a_x, a_y, a_z, ω_x, ω_y, ω_z
  (e.g. phyphox or Arduino export). Unknown column names can be selected in the GUI.

## Demo data

`python main.py --demo` creates `demo_data/` with a synthetic video, an IMU CSV and
`ground_truth.json` (true offset 2.35 s). Result of the test:
event-based offset error ≈ 15 ms (≈ 1 video frame), cross-correlation error < 1 ms.
