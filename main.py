"""
main.py
=======

Entry point of the Luge Start analysis.

Pipeline
--------
    1. Video  : track the ArUco marker (ID 42) in every frame -> x(t), y(t)
    2. Video  : detect the maximum extension (rearmost sled position)
    3. IMU    : load a_x..a_z, w_x..w_z from CSV, filter, detect the same event
    4. Sync   : offset = t_imu_event - t_video_event (+ optional cross-correlation)
    5. GUI    : "Measurement" tab shows all signals on one common time axis

Usage
-----
    python main.py                                  # start the GUI (empty)
    python main.py --demo                           # create synthetic demo data and show it
    python main.py --video run1.mp4 --imu run1.csv  # start the GUI with these files
    python main.py --video run1.mp4 --imu run1.csv --no-gui --out result.csv
                                                    # analysis without GUI (console only)

Options for the IMU axis:
    --axis ax|ay|az   which IMU axis points in the direction of travel (default ax)
    --invert          if this axis points backwards
    --xcorr           use the cross-correlation refined offset
"""

import argparse
import json
import os
import sys

from luge_analysis import config


def parse_args():
    parser = argparse.ArgumentParser(description="Luge start analysis: video + IMU synchronisation")
    parser.add_argument("--video", help="video file of the start (side view, ArUco marker 42)")
    parser.add_argument("--imu", help="IMU CSV file (time, ax, ay, az, gx, gy, gz)")
    parser.add_argument("--demo", action="store_true",
                        help="generate synthetic demo data (folder demo_data/) and use it")
    parser.add_argument("--no-gui", action="store_true",
                        help="run the analysis in the console only")
    parser.add_argument("--out", help="(--no-gui) save the synchronized table to this CSV file")
    parser.add_argument("--axis", default=config.IMU_FORWARD_AXIS, choices=["ax", "ay", "az"],
                        help="IMU axis that points forward (default: %(default)s)")
    parser.add_argument("--invert", action="store_true", help="invert the forward IMU axis")
    parser.add_argument("--xcorr", action="store_true",
                        help="use the offset refined by cross-correlation")
    return parser.parse_args()


def run_console(video_path, imu_path, args, ground_truth_path=None):
    """Run the complete pipeline without GUI and print the result."""
    # Imports here so that the console mode does not need Tkinter at all
    from luge_analysis.imu_processing import load_imu_csv
    from luge_analysis.synchronization import (build_synchronized_table, summary_text,
                                               synchronize)
    from luge_analysis.video_tracking import track_video

    if not video_path or not imu_path:
        sys.exit("--no-gui needs --video and --imu (or --demo).")

    def progress(i, n):
        print(f"\rTracking marker: frame {i}/{n}", end="", flush=True)

    track = track_video(video_path, progress_callback=progress)
    print()
    imu = load_imu_csv(imu_path)
    sync = synchronize(track, imu, axis=args.axis, sign=-1 if args.invert else 1,
                       use_xcorr=args.xcorr)
    print()
    print(summary_text(track, imu, sync))

    # With demo data we know the true offset -> show the error
    if ground_truth_path and os.path.exists(ground_truth_path):
        with open(ground_truth_path, encoding="utf-8") as f:
            truth = json.load(f)
        true_offset = truth["true_offset_s"]
        print("\nCHECK WITH DEMO GROUND TRUTH")
        print(f"  true offset          : {true_offset:+.4f} s")
        print(f"  error event based    : {1000 * (sync.offset_event - true_offset):+.1f} ms")
        if sync.offset_xcorr is not None:
            print(f"  error cross-corr.    : {1000 * (sync.offset_xcorr - true_offset):+.1f} ms")

    if args.out:
        build_synchronized_table(track, imu, sync).to_csv(args.out, index=False, float_format="%.6f")
        print(f"\nSynchronized table saved to {args.out}")


def main():
    args = parse_args()
    video_path, imu_path, truth_path = args.video, args.imu, None

    if args.demo and args.no_gui:
        from luge_analysis.demo_data import generate_demo_data
        print("Generating demo data in ./demo_data ...")
        paths = generate_demo_data(os.path.join(os.getcwd(), "demo_data"))
        video_path, imu_path, truth_path = paths["video"], paths["imu"], paths["ground_truth"]

    if args.no_gui:
        run_console(video_path, imu_path, args, truth_path)
    else:
        from luge_analysis.gui import run_app
        run_app(video_path=video_path, imu_path=imu_path, demo=args.demo,
                axis=args.axis, invert=args.invert, xcorr=args.xcorr)


if __name__ == "__main__":
    main()
