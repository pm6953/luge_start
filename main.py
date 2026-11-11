"""
main.py
=======

Start the luge start measurement GUI:

    python main.py

Owner: Pia

Overview of the project (one file per requirement, see README.md for owners):

    luge_analysis/imu_processing.py         IMU CSV -> a_x..a_z, w_x..w_z
    luge_analysis/video_tracking.py         camera + ArUco marker -> x, y
    luge_analysis/event_detection/imu.py    maximum extension in the IMU
    luge_analysis/event_detection/video.py  maximum extension in the video
    luge_analysis/synchronization.py        common time axis (event at t = 0)
    luge_analysis/gui.py                    window with the "Measurement" tab
    luge_analysis/demo_data.py              synthetic test data
    luge_analysis/config.py                 settings (marker size, CSV columns, ...)
"""

from luge_analysis.gui import run_app

if __name__ == "__main__":
    run_app()
