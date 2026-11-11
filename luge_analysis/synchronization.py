"""
synchronization.py                Owner: Ines
==================
(uses detect_imu_event from Julius and detect_video_event from Ines)

Requirement: "Synchronize the two measurements".

Camera and IMU are started by hand, so each one has its own clock that starts
at 0 at a different moment. The maximum extension happens at ONE real moment,
but each device sees it at a different time on its own clock:

    video clock:  0 ------- t_video_event ------>
    IMU clock:    0 ------------- t_imu_event --->

We shift both signals so that this event is at t = 0 for both:

    t_sync = t_video - t_video_event      (video)
    t_sync = t_imu   - t_imu_event        (IMU)

Now both signals share one common time axis:
    t < 0 : preparation / rocking,   t = 0 : maximum extension,   t > 0 : pull.
"""

from .event_detection import detect_imu_event, detect_video_event


def synchronize(video, imu):
    """
    Detect the event in both signals and add the synchronized time axis
    "t_sync" to both dictionaries. Returns the two event times and the offset.
    """
    t_video_event = detect_video_event(video)
    t_imu_event = detect_imu_event(imu)

    video["t_sync"] = video["t"] - t_video_event
    imu["t_sync"] = imu["t"] - t_imu_event

    # Offset between the two clocks (t_imu = t_video + offset), for information
    offset = t_imu_event - t_video_event
    return t_video_event, t_imu_event, offset
