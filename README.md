# luge_start

Measurement of the luge start with a **camera + ArUco marker** and an **IMU**,
synchronisation of both measurements and a **Tkinter GUI**.

## Installation and start

```bash
pip install -r requirements.txt
python main.py
```

In the window: **Open video** + **Open IMU CSV** (or **Load demo data** for a synthetic test).
The *Measurement* tab then shows x, y (camera), a_x..a_z and ω_x..ω_z (IMU) on one common
time axis, with t = 0 at the maximum extension.

## Files and owners

| File | Content | Owner |
|------|---------|-------|
| `luge_analysis/imu_processing.py` | read CSV, calibration, IMU time axis → a_x..a_z, ω_x..ω_z | Julius |
| `luge_analysis/video_tracking.py` | marker tracking → x, y in metres | Ines |
| `luge_analysis/event_detection/imu.py` | maximum extension in the IMU signal | Julius |
| `luge_analysis/event_detection/video.py` | maximum extension in the video signal | Ines |
| `luge_analysis/event_detection/__init__.py` | passes both functions on | – |
| `luge_analysis/synchronization.py` | synchronisation of both measurements | Ines |
| `luge_analysis/gui.py` | window and measurement tab | Pia |
| `luge_analysis/demo_data.py` | synthetic test data (true offset 2.35 s); format given by Julius and Ines | Pia |
| `luge_analysis/config.py` | settings; everyone changes only their own section (IMU Julius, marker Ines, GUI Pia) | All |
| `main.py` | starts the GUI | Pia |
| `README.md` | everyone updates their own part | All |
| `.gitignore` | leave as it is | – |

### Interfaces between the parts

```python
# Julius delivers
imu = load_imu_csv(path)        # {"t", "ax", "ay", "az", "gx", "gy", "gz"}  [s, m/s², rad/s]
t_imu_event = detect_imu_event(imu)        # [s], IMU clock

# Ines delivers
video = track_video(path)       # {"t", "x", "y"}  [s, m, m]
t_video_event = detect_video_event(video)  # [s], video clock
synchronize(video, imu)         # adds "t_sync" to both dictionaries

# Pia uses these to plot
```

As long as these formats stay the same, everyone can work independently.

## Before using real data

* Set `MARKER_LENGTH_M` in `config.py` to the size of your printed marker.
* Set `IMU_COLUMNS` and `IMU_TIME_TO_SECONDS` to match your CSV file.
* Set `IMU_FORWARD_AXIS` / `IMU_FORWARD_SIGN` according to how the IMU is mounted.
* The IMU recording must start with the sled at rest (≥ 0.5 s).


## IMU- Thinkabout answers (Julius)
- Imu is fixed to the lugecenter
- Orientation, right-hand-rule
    x-Axis: forward in travel-direktion
    y-Axis: points to the left
    z-Axis: points up
- Expected accleerations and velocities
    z = +9,81 m/s^2
    y = +-0
    x = 0, negative-positive acceleration 
        ai-guess: +-5-6 m/s^2 during backward-/forward-movement; 
        8-9 m/s^2, maximum extension-release
- 6 channels, ax, ay, az, ωx, ωy, ωz
    ax mot important one!
# CSV file (Xsens DOT)
- Sensor: Xsens DOT, recording mode at 60Hz (range ±16 g, ±2000 °/s -> no clipping expected).
- Columns used: SampleTimeFine (time), Acc_X/Y/Z [m/s²], Gyr_X/Y/Z.
  Everything else (Euler, quaternions, FreeAcc, magnetometer) is ignored.
- Time: SampleTimeFine in µs -> IMU_TIME_TO_SECONDS = 1e-6.
- Open: gyro unit in the export (°/s or rad/s) and possible metadata lines above the header -> check with the first test export.
# Drift & Noise
- low pass filter- Butterworth with around 10-20Hz cutoff
- use filtfilt
# How do you detect the maximum extension, and how reliable is it?
- Maximum extension = end of the compression: arms fully stretched forward, sled at its REARMOST position.
  There the sled stops moving backward and starts moving forward -> velocity v = 0, NOT a = 0.
- Detection (`detect_imu_event` in `event_detection/imu.py`):
  1. remove the offset of ax (mean of the rest phase, `IMU_REST_DURATION_S`)
  2. integrate ax -> forward velocity v (starting after the rest phase)
  3. start of the final pull = first moment with v >= 90 % of v_max
  4. event = last change of v from - to + before the pull, if the sled really moved backward before it
     and forward after it (`IMU_EVENT_MIN_BACK_SPEED_MS` / `IMU_EVENT_MIN_FWD_SPEED_MS`)
  5. exact time by linear interpolation between the two samples
- In the ax plot the event lies in the rising POSITIVE part before the ax peak (sled is braked at the back).
  The zero crossing of ax before the peak is the fastest BACKWARD movement (0.3-1.3 s earlier in our tests),
  the ax peak itself is during the pull (0.3-1 s later) -> neither of them is the maximum extension.
- Reliability:
  - found in all 5 test recordings; `test_video_markers.py` gives an offset error of < 0.01 s on demo data
  - v comes from integrating ax, so a small offset error makes v drift and shifts the zero crossing.
    Example: rest phase 0.5 s instead of 1.0 s moves the event in test_6 by 0.24 s.
    -> the sled must really be at rest at the beginning, and the time to the event should be short
  - the 5 Hz low-pass filter smooths the curve but, with filtfilt, does not shift it in time
  - the video minimum of x(t) does not need integration and is the more robust reference;
    `synchronization.py` compares both signals and warns if they do not match

## Video and synchronisation (Ines)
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
  - IMU: forward velocity (`forward_velocity`: integral of a_x, v = 0 at the end of the rest phase) changes
    from backward to forward before the pull (`detect_imu_event` in `event_detection/imu.py`, Julius)
  - NOT the biggest forward acceleration (`detect_imu_peak` in `imu.py`): that comes later, during the pull.
- `synchronize(video, imu)`: t_sync = t - t_event for both, offset = t_imu_event - t_video_event.
  It also compares the video acceleration with a_x of the IMU (`video["sync_info"]`) and warns if they do not match.
- Test without real data: `python test_video_markers.py` (two markers, hidden / blurred on purpose, offset check).
- Both markers should be visible together for a few frames (`VIDEO_MIN_PAIR_FRAMES`), e.g. at the start while
  the sled is at rest. The IMU recording must start with the sled at rest (`IMU_REST_DURATION_S`).
