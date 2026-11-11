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
