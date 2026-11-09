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

## Files (one per requirement)

| File | Requirement |
|------|-------------|
| `luge_analysis/video_tracking.py` | camera + marker → x, y |
| `luge_analysis/imu_processing.py` | IMU → a_x..a_z, ω_x..ω_z |
| `luge_analysis/event_detection.py` | maximum extension in video and IMU |
| `luge_analysis/synchronization.py` | synchronisation of both measurements |
| `luge_analysis/gui.py` | GUI with measurement tab |
| `luge_analysis/config.py` | settings (marker size, CSV column names, IMU axis) |
| `luge_analysis/demo_data.py` | synthetic test data (true offset 2.35 s) |

## Before using real data

* Set `MARKER_LENGTH_M` in `config.py` to the size of your printed marker.
* Set `IMU_COLUMNS` and `IMU_TIME_TO_SECONDS` to match your CSV file.
* Set `IMU_FORWARD_AXIS` / `IMU_FORWARD_SIGN` according to how the IMU is mounted.
* The IMU recording must start with the sled at rest (≥ 0.5 s).
