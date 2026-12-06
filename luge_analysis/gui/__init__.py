"""
gui - the Tkinter GUI that shows, analyses and saves a luge start measurement.
"""

# Matplotlib must use the Tk backend to be shown inside the window.
# Set here, BEFORE any file of this folder imports matplotlib.
import matplotlib
matplotlib.use("TkAgg")

from .app import LugeStartApp, run_app   # noqa: E402  (after matplotlib.use)
