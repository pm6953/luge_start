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
- looking for the 0 (=shift of movment direction) right befor the biggest x-acceleration
- 

## Video and synchronisation (Ines)
- Two identical ArUco markers (DICT_6X6_250, ID 42, same size) are glued to the sled, a fixed distance apart,
  so at least one is visible if the other one is covered. Camera: side view, looking perpendicular at the sled.
- `track_video` finds all markers with ID 42 in each frame. In frames with both markers it measures the
  distance between them (left = A, right = B). The sled position is the position of marker A:
  both visible -> average of A and (B - distance); one visible -> the candidate (p or p - distance)
  that is closest to the previous position; none -> gap (gaps <= 0.2 s are interpolated).
- Pixels -> metres: `MARKER_LENGTH_M / median marker side in pixels` (measure the printed marker!).
- Maximum extension in the video: last pronounced minimum of x before the final pull (`event_detection/video.py`).
- `synchronize(video, imu)`: t_sync = t - t_event for both, offset = t_imu_event - t_video_event.
  It also compares the video acceleration with a_x of the IMU (`video["sync_info"]`) and warns if they do not match.
- Test without real data: `python test_video_markers.py` (two markers, hidden on purpose).
- Both markers must be visible together for at least a few frames (`VIDEO_MIN_PAIR_FRAMES`), e.g. at the
  start while the sled is at rest.
