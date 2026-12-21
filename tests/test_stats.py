from tracker.stats import busiest_moment, count_unique_by_class, objects_per_frame, summarize_tracks


def det(frame, track_id, cls="person", conf=0.9):
    return {"frame": frame, "time_sec": frame / 10, "track_id": track_id, "class_name": cls,
            "confidence": conf, "x1": 0, "y1": 0, "x2": 1, "y2": 1}


def test_summarize_groups_by_track_and_drops_short_tracks():
    dets = [det(f, 1) for f in range(5)] + [det(f, 2, "car") for f in range(2)]
    s = summarize_tracks(dets, min_frames=3)
    assert len(s) == 1
    assert s[0].track_id == 1
    assert s[0].frames_seen == 5
    assert s[0].first_seen_sec == 0.0 and s[0].last_seen_sec == 0.4
    assert s[0].duration_sec == 0.4


def test_summarize_ignores_detections_without_track_id():
    dets = [det(f, None) for f in range(10)]
    assert summarize_tracks(dets) == []


def test_majority_class_wins_when_tracker_flips_class():
    dets = [det(0, 7, "car"), det(1, 7, "car"), det(2, 7, "truck")]
    assert summarize_tracks(dets)[0].class_name == "car"


def test_average_confidence():
    dets = [det(0, 1, conf=0.8), det(1, 1, conf=0.6), det(2, 1, conf=1.0)]
    assert summarize_tracks(dets)[0].avg_confidence == 0.8


def test_count_unique_by_class_sorted_desc():
    dets = [det(f, t, c) for t, c in [(1, "car"), (2, "person"), (3, "person")] for f in range(3)]
    assert count_unique_by_class(summarize_tracks(dets)) == {"person": 2, "car": 1}


def test_objects_per_frame():
    dets = [det(0, 1), det(0, 2), det(2, 1, "car")]
    series = objects_per_frame(dets, num_frames=3)
    assert series["person"] == [2, 0, 0]
    assert series["car"] == [0, 0, 1]


def test_busiest_moment_and_empty_input():
    dets = [det(0, 1), det(1, 1), det(1, 2), det(1, 3)]
    assert busiest_moment(dets) == (0.1, 3)
    assert busiest_moment([]) is None
