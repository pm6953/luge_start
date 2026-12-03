"""
luge_analysis/gui/                Owner: Pia
==================

Requirement: "GUI for the measurement with a measurement tab that shows the
synchronized signals". Everything that is SHOWN or SAVED is in this folder;
measuring, detecting and synchronizing are done by the other modules
(video_tracking, imu_processing, event_detection, synchronization).

Built with the building blocks from lecture notebook "02_Tkinter_GUI.ipynb":
    - tk.Tk() main window                         (step 1)
    - Buttons with callback functions             (step 3)
    - StringVar / BooleanVar                      (step 4)
    - Matplotlib figure inside Tkinter            (step 5)
    - ttk.Notebook with a "Measurement" tab       (step 6)
    - filedialog to choose the files              (step 7)

Files:
    app.py              main window: buttons, tabs, status line, load / save
    measurement_tab.py  "Measurement" tab: video + synchronized plots, markers,
                        sync check (only SHOWS Ines' check), explanation of t₀
    analysis_tab.py     "Analysis" tab: video player (jump to a frame, cursor line in
                        the signals), key figures + velocity plot
    live_recording.py   "Live recording" window: camera picture with the markers
                        detected live (Ines' detector), Start / Stop recording,
                        saved as data/video/<name>.mp4 with the measured frame rate
    widgets.py          building blocks: VideoPlayer, Timeline, PlotStack,
                        PlotCursor, SignalPlot
    data_sources.py     the ONLY place where the GUI calls the other modules
                        (tracking, IMU, synchronization, sync check)
    analysis.py         key figures of a start (no Tkinter)
    report.py           PDF report + plot drawing shared with the GUI (no Tkinter)
    storage.py          save / load a measurement (no Tkinter)

The GUI only works with the data types from models.py
(ImuData, VideoTrack, SynchronizedMeasurement).

Window layout:
    Recording: [test_1 v] [Load data] [Save measurement]
                                    [● Live recording] [Open video] [Open IMU CSV]
    +-- Measurement | Analysis ------------------------------------------+
    | video      | sync check (Ines)                                     |
    | slider     | what t₀ is / how video and IMU are aligned            |
    | Play Stop  | [x]Camera: x [ ]y | [x]Acceleration: a_x [ ]a_y [ ]a_z |
    | markers    | only the ticked plots, below each other, one time axis |
    +-------------------------------------------------------------------+
    status line
"""

# Matplotlib must use the Tk backend to be shown inside the window.
# Set here, BEFORE any file of this folder imports matplotlib.
import matplotlib
matplotlib.use("TkAgg")

from .app import LugeStartApp, run_app   # noqa: E402  (after matplotlib.use)
