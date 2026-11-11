"""
event_detection
===============

Detection of the maximum extension, split into two files:

    imu.py    detect_imu_event(imu)       Owner: Julius
    video.py  detect_video_event(video)   Owner: Ines

This file only passes both functions on, so that other modules can write
    from .event_detection import detect_imu_event, detect_video_event
"""

from .imu import detect_imu_event
from .video import detect_video_event

__all__ = ["detect_imu_event", "detect_video_event"]
