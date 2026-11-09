"""
luge_analysis
=============

Package for the "Luge Start" project.

The package is split into small modules, each responsible for one step of the
measurement pipeline:

    config.py           -> all tunable parameters in one place
    video_tracking.py   -> track the ArUco marker in a video file (x, y per frame)
    imu_processing.py   -> load + filter IMU data (a_x..a_z, w_x..w_z) from a CSV file
    event_detection.py  -> find the "maximum extension" event in video and IMU
    synchronization.py  -> compute the time offset and build a synchronized table
    demo_data.py        -> generate a synthetic test video + IMU CSV (known offset)
    gui.py              -> Tkinter GUI with a "Measurement" tab showing synced signals

The entry point of the application is ``main.py`` in the project root.
"""
