"""Command line entry point.

Example:
    python -m tracker.cli samples/street.mp4 --out output --classes person car
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .chart import plot_timeline
from .pipeline import process_video


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Detect and track objects in a video with YOLO.")
    p.add_argument("video", help="Path to an input video (mp4, avi, ...)")
    p.add_argument("--out", default="output", help="Output folder (default: output)")
    p.add_argument("--model", default="yolov8n.pt", help="YOLO weights (default: yolov8n.pt)")
    p.add_argument("--conf", type=float, default=0.35, help="Confidence threshold (default: 0.35)")
    p.add_argument("--classes", nargs="*", help="Only these classes, e.g. person car")
    p.add_argument("--every-nth", type=int, default=1, help="Process every Nth frame to run faster")
    a = p.parse_args(argv)

    summary = process_video(a.video, a.out, a.model, a.conf, a.classes, a.every_nth)
    plot_timeline(summary.pop("_timeline"), summary["fps"] / a.every_nth, Path(a.out) / "timeline.png")

    print(f"Processed {summary['frames_processed']} frames ({summary['duration_sec']} s)")
    print("Unique objects:", summary["unique_objects_by_class"] or "none")
    if summary["busiest_moment"]:
        b = summary["busiest_moment"]
        print(f"Busiest moment: {b['objects']} objects at {b['time_sec']} s")
    print(f"Results in: {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
