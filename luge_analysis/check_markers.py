"""
check_markers.py                  Owner: Ines
================

Check BEFORE (or right after) recording that both ArUco markers are detected.
It uses exactly the same detector and settings as the video analysis (config.py).

From the project folder:

    python -m luge_analysis.check_markers           # webcam / camera 0
    python -m luge_analysis.check_markers 1         # another camera (1, 2, ...)
    python -m luge_analysis.check_markers http://192.168.0.12:8080/video   # phone as IP camera
    python -m luge_analysis.check_markers data/video/test_1.mp4  # a short test recording

In the window:
    green box  = marker found (with its size in the reduced picture used for detection)
    top lines  = A / B found?, distance between them, detection rate of the last 2 s
Press q (or Esc) to stop. A summary is printed at the end.

What you want to see:
    - A and B both found in (almost) every frame while the sled stands still,
    - both still found while you rock the sled back and forth (motion blur!),
    - each marker at least ~40 px in the detection picture,
    - the distance A-B close to what you measured on the sled.
"""

import sys
from collections import deque

import cv2
import numpy as np

from luge_analysis import config
from luge_analysis.video_tracking import _detect_raw, _make_detectors, _marker_specs

MIN_SIZE_PX = 40          # smaller markers (in the detection picture) are often missed
HISTORY_S = 2.0           # detection rate is computed over this many seconds


def open_source(arg):
    source = int(arg) if arg.isdigit() else arg
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open {arg!r}.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    return cap, fps if fps and fps > 1 else 30.0


def main():
    cap, fps = open_source(sys.argv[1] if len(sys.argv) > 1 else "0")
    detectors = _make_detectors()
    specs = _marker_specs()
    history = deque(maxlen=int(HISTORY_S * fps))
    totals = {"frames": 0, "A": 0, "B": 0, "both": 0}
    sizes = {"A": [], "B": []}
    distances = []

    print(f"Looking for A = ID {specs['A'][1]} and B = ID {specs['B'][1]}, "
          f"marker size {config.MARKER_LENGTH_M * 100:.1f} cm. Press q to stop.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = 1.0
        if config.VIDEO_MAX_DETECT_WIDTH and gray.shape[1] > config.VIDEO_MAX_DETECT_WIDTH:
            scale = config.VIDEO_MAX_DETECT_WIDTH / gray.shape[1]
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        candidates = _detect_raw(detectors, gray)
        found = {label: max(c, key=lambda m: m[2]) if c else None for label, c in candidates.items()}

        lines = []
        for label in ("A", "B"):
            m = found[label]
            if m is None:
                lines.append((f"{label} (ID {specs[label][1]}): NOT FOUND", (0, 0, 255)))
                continue
            totals[label] += 1
            sizes[label].append(m[2])
            pts = (m[3] / scale).astype(np.int32)
            cv2.polylines(frame, [pts], True, (0, 255, 0), 3)
            cv2.putText(frame, label, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            small = m[2] < MIN_SIZE_PX
            lines.append((f"{label} (ID {specs[label][1]}): found, {m[2]:.0f} px"
                          + ("  <- TOO SMALL, move closer" if small else ""),
                          (0, 165, 255) if small else (0, 200, 0)))

        both = found["A"] is not None and found["B"] is not None
        totals["frames"] += 1
        totals["both"] += both
        history.append(both)
        if both:
            a, b = found["A"], found["B"]
            metres_per_px = config.MARKER_LENGTH_M / np.mean([a[2], b[2]])
            d = np.hypot(b[0] - a[0], b[1] - a[1]) * metres_per_px
            distances.append(d)
            lines.append((f"distance A-B: {d * 100:.1f} cm", (255, 255, 255)))
        lines.append((f"both found in the last {HISTORY_S:.0f} s: {np.mean(history):.0%}", (255, 255, 255)))

        for k, (text, colour) in enumerate(lines):
            y = 40 + 40 * k
            cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
            cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2)

        h, w = frame.shape[:2]
        view = cv2.resize(frame, None, fx=min(1.0, 1280 / w), fy=min(1.0, 1280 / w))
        cv2.imshow("check_markers (q = quit)", view)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()

    n = max(1, totals["frames"])
    print(f"\n{totals['frames']} frames")
    for label in ("A", "B"):
        size = f", size {np.median(sizes[label]):.0f} px (min {np.min(sizes[label]):.0f})" if sizes[label] else ""
        print(f"  marker {label}: found in {totals[label] / n:.0%}{size}")
    print(f"  both together: {totals['both'] / n:.0%}")
    if distances:
        print(f"  distance A-B: {np.median(distances) * 100:.1f} cm (compare with your ruler)")
    if totals["both"] < 5:
        print("  WARNING: both markers were (almost) never seen together - the analysis needs at least "
              f"{config.VIDEO_MIN_PAIR_FRAMES} such frames to measure their distance.")


if __name__ == "__main__":
    main()
