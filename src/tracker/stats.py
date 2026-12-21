"""Pure functions that turn raw detections into statistics.

These functions do not depend on YOLO or OpenCV, so they are easy to unit-test.
A "detection" is a dict with keys: frame, time_sec, track_id, class_name, confidence, x1, y1, x2, y2.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, asdict


@dataclass
class TrackSummary:
    track_id: int
    class_name: str
    first_seen_sec: float
    last_seen_sec: float
    frames_seen: int
    avg_confidence: float

    @property
    def duration_sec(self) -> float:
        return round(self.last_seen_sec - self.first_seen_sec, 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["duration_sec"] = self.duration_sec
        return d


def summarize_tracks(detections: list[dict], min_frames: int = 3) -> list[TrackSummary]:
    """Group detections by track_id and build one summary per tracked object.

    Tracks seen in fewer than `min_frames` frames are dropped, because they are
    usually short false positives. Detections without a track_id are ignored.
    """
    groups: dict[int, list[dict]] = defaultdict(list)
    for det in detections:
        if det.get("track_id") is None:
            continue
        groups[int(det["track_id"])].append(det)

    summaries = []
    for track_id, dets in groups.items():
        if len(dets) < min_frames:
            continue
        # A tracker can rarely switch class for the same id; take the most common class.
        class_counts: dict[str, int] = defaultdict(int)
        for d in dets:
            class_counts[d["class_name"]] += 1
        class_name = max(class_counts, key=class_counts.get)
        times = [d["time_sec"] for d in dets]
        summaries.append(
            TrackSummary(
                track_id=track_id,
                class_name=class_name,
                first_seen_sec=round(min(times), 2),
                last_seen_sec=round(max(times), 2),
                frames_seen=len(dets),
                avg_confidence=round(sum(d["confidence"] for d in dets) / len(dets), 3),
            )
        )
    return sorted(summaries, key=lambda s: s.first_seen_sec)


def count_unique_by_class(summaries: list[TrackSummary]) -> dict[str, int]:
    """How many different objects of each class appeared in the video."""
    counts: dict[str, int] = defaultdict(int)
    for s in summaries:
        counts[s.class_name] += 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def objects_per_frame(detections: list[dict], num_frames: int) -> dict[str, list[int]]:
    """For each class, how many objects are visible in each frame (for a timeline chart)."""
    series: dict[str, list[int]] = defaultdict(lambda: [0] * num_frames)
    for det in detections:
        f = det["frame"]
        if 0 <= f < num_frames:
            series[det["class_name"]][f] += 1
    return dict(series)


def busiest_moment(detections: list[dict]) -> tuple[float, int] | None:
    """Return (time_sec, object_count) of the frame with the most detections."""
    per_frame: dict[int, int] = defaultdict(int)
    time_of: dict[int, float] = {}
    for det in detections:
        per_frame[det["frame"]] += 1
        time_of[det["frame"]] = det["time_sec"]
    if not per_frame:
        return None
    frame = max(per_frame, key=lambda f: (per_frame[f], -f))
    return round(time_of[frame], 2), per_frame[frame]
