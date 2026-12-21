# Video Object Detection & Tracking

Detects and tracks objects in a video with **YOLOv8** and **OpenCV**, and turns the raw detections into useful statistics: how many different objects appeared, when each one entered and left the frame, and when the scene was busiest.

![Annotated frame](docs/annotated_frame.jpg)

## What it does

1. **Reads the video frame by frame** with OpenCV.
2. **Detects objects** in each frame with a pretrained YOLOv8 model (80 COCO classes: person, car, bus, dog, ...).
3. **Tracks objects across frames** (ByteTrack), so the same person keeps the same id from frame to frame.
4. **Writes the results:**
   - `annotated.mp4` - the video with boxes, class names, confidence and track ids
   - `detections.csv` - one row per object per frame
   - `summary.json` - per-object stats (first/last seen, duration, average confidence) and unique objects per class
   - `timeline.png` - how many objects of each class are visible over time

![Timeline](docs/timeline.png)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# on Windows PowerShell: $env:PYTHONPATH="src"
PYTHONPATH=src python -m tracker.cli samples/demo.mp4 --out output
```

Example output:

```
Processed 60 frames (4.0 s)
Unique objects: {'person': 2, 'bus': 1}
Busiest moment: 3 objects at 0.07 s
```

The YOLO weights (`yolov8n.pt`, ~6 MB) download automatically on the first run.

### Options

| Flag | Meaning |
| --- | --- |
| `--classes person car` | Track only these classes |
| `--conf 0.5` | Confidence threshold (default 0.35) |
| `--every-nth 3` | Process every 3rd frame, faster on long videos |
| `--model yolov8s.pt` | A larger, more accurate model |

## Project structure

```
src/tracker/
  pipeline.py   # OpenCV video loop + YOLO detection/tracking + output files
  stats.py      # pure functions: group detections into tracks, counts, busiest moment
  chart.py      # timeline chart (matplotlib)
  cli.py        # command line interface
tests/
  test_stats.py # unit tests for the statistics logic (no model needed)
```

The statistics logic is kept separate from the model, so it can be unit-tested fast without a GPU or model weights. The tests run in GitHub Actions on every push.

## Design notes

- **Short tracks are filtered out** (fewer than 3 frames), because they are usually false positives.
- **Class flips:** a tracker can sometimes label the same object as `car` in one frame and `truck` in the next. Each track takes its most common class.
- **Speed:** `yolov8n` on CPU processes about 7 frames per second at 640x480. `--every-nth` trades temporal detail for speed.

## Tech stack

Python · PyTorch · Ultralytics YOLOv8 · ByteTrack · OpenCV · NumPy · Matplotlib · pytest · GitHub Actions
