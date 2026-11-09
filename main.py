"""
main.py
=======

Start the luge start measurement GUI:

    python main.py

Overview of the project (one file per requirement):

    luge_analysis/video_tracking.py   camera + ArUco marker -> x, y
    luge_analysis/imu_processing.py   IMU CSV -> a_x..a_z, w_x..w_z
    luge_analysis/event_detection.py  maximum extension in video and IMU
    luge_analysis/synchronization.py  common time axis (event at t = 0)
    luge_analysis/gui.py              window with the "Measurement" tab
    luge_analysis/config.py           settings (marker size, CSV columns, ...)
    luge_analysis/demo_data.py        synthetic test data
"""

from luge_analysis.gui import run_app

if __name__ == "__main__":
    run_app()
