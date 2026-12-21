"""Video pipeline: read frames with OpenCV, detect + track with YOLO, write results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from .stats import busiest_moment, count_unique_by_class, objects_per_frame, summarize_tracks

CSV_FIELDS = ["frame", "time_sec", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]


def process_video(
    video_path: str | Path,
    out_dir: str | Path = "output",
    model_name: str = "yolov8n.pt",
    conf: float = 0.35,
    classes: list[str] | None = None,
    every_nth: int = 1,
) -> dict:
    """Run detection and tracking on a video.

    Writes to `out_dir`:
      annotated.mp4    - the video with boxes, class names and track ids
      detections.csv   - one row per object per frame
      summary.json     - per-object and per-class statistics
    Returns the summary dict.
    """
    video_path, out_dir = Path(video_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    model = YOLO(model_name)
    class_ids = None
    if classes:
        name_to_id = {v: k for k, v in model.names.items()}
        unknown = [c for c in classes if c not in name_to_id]
        if unknown:
            raise ValueError(f"Unknown classes {unknown}. Available: {sorted(name_to_id)}")
        class_ids = [name_to_id[c] for c in classes]

    writer = cv2.VideoWriter(
        str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps / every_nth, (width, height)
    )

    detections: list[dict] = []
    frame_idx = 0
    processed = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % every_nth == 0:
            # persist=True keeps the tracker state between frames, so ids stay stable.
            result = model.track(frame, persist=True, conf=conf, classes=class_ids, verbose=False)[0]
            time_sec = frame_idx / fps
            boxes = result.boxes
            if boxes is not None and len(boxes):
                ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
                for (x1, y1, x2, y2), c, k, tid in zip(
                    boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist(), ids
                ):
                    detections.append({
                        "frame": processed,
                        "time_sec": round(time_sec, 3),
                        "track_id": tid,
                        "class_name": model.names[k],
                        "confidence": round(c, 3),
                        "x1": round(x1), "y1": round(y1), "x2": round(x2), "y2": round(y2),
                    })
            writer.write(result.plot())
            processed += 1
        frame_idx += 1

    cap.release()
    writer.release()

    with open(out_dir / "detections.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(detections)

    tracks = summarize_tracks(detections)
    peak = busiest_moment(detections)
    summary = {
        "video": video_path.name,
        "fps": round(fps, 2),
        "frames_processed": processed,
        "duration_sec": round(frame_idx / fps, 2),
        "unique_objects_by_class": count_unique_by_class(tracks),
        "busiest_moment": {"time_sec": peak[0], "objects": peak[1]} if peak else None,
        "tracks": [t.to_dict() for t in tracks],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["_timeline"] = objects_per_frame(detections, processed)
    return summary
