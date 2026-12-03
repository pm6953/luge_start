"""
main.py
=======

Start the luge start measurement GUI:

    python main.py

Owner: Pia

Overview of the project (see README.md for the owners):

    main.py                                 this file: starts the GUI
    luge_analysis/                          the modules
        video_tracking.py                   camera + ArUco marker -> x, y
        imu_processing.py                   IMU CSV -> a_x..a_z, w_x..w_z
        event_detection/                    maximum extension in the video and in the IMU
        synchronization.py                  common time axis (event at t = 0) + sync check
        gui/                                the GUI: Measurement + Analysis tab, saving, report
        models.py                           data types passed between the modules
        config.py                           settings (marker size, CSV columns, folders, ...)
    data/                                   input files: data/video/*.mp4 + data/imu/*.csv
    results/                                saved measurements (button "Save measurement")
    notebooks/                              experiments and prototyping
"""

from luge_analysis.gui import run_app

if __name__ == "__main__":
    run_app()
