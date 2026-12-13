# Object Detection and Multi-Object Tracking with YOLO and OpenCV

**Author:** Nisarg Pawar

A modular, real-time object detection and tracking pipeline leveraging **Ultralytics YOLOv8** and **OpenCV** with support for **ByteTrack** and **BoT-SORT**.

---

## Features

- **Multi-Object Tracking (MOT)**: Built-in support for ByteTrack and BoT-SORT via `persist=True`.
- **Flexible Input Sources**: Run seamlessly on pre-recorded video files (`.mp4`, `.avi`, `.mov`) or live webcam streams (`source 0`).
- **Telemetry HUD**: Real-time Heads-Up Display showing FPS, tracker name, active track count, and total unique objects observed.
- **Motion Trajectory Trails**: Renders color-coded historical paths following tracked targets.
- **Video Persistence**: Export fully annotated tracking videos using OpenCV's `VideoWriter`.
- **Pre-packaged Sample Videos**: Includes synthetic traffic generator (`generate_sample_video.py`) and real-world road traffic footage (`assets/real_traffic.mp4`).

---

## Project Structure

```
codeAlpha project 3/
├── .venv/                      # Python 3.13 virtual environment
├── assets/
│   ├── real_traffic.mp4        # Real-world traffic test video (Intel IoT dataset)
│   ├── sample_video.mp4        # Synthesized multi-object test video
│   └── output/                 # Destination folder for exported tracked videos
│       ├── tracked_real_traffic_bytetrack.mp4
│       ├── tracked_real_traffic_botsort.mp4
│       ├── tracked_bytetrack.mp4
│       └── tracked_botsort.mp4
├── src/
│   ├── __init__.py
│   └── tracker.py              # YOLOTracker class wrapping MOT logic and HUD drawing
├── generate_sample_video.py    # Script generating synthetic test video
├── main.py                     # CLI entrypoint for video / webcam tracking
├── requirements.txt            # Project dependencies
├── report.md                   # Comprehensive experimental and technical report
└── README.md                   # Project documentation
```

---

## Installation & Setup

### 1. Prerequisites
- Python 3.13 (or 3.10–3.12)
- Windows / macOS / Linux

### 2. Activate the Virtual Environment
On Windows:
```powershell
.venv\Scripts\activate
```
On macOS / Linux:
```bash
source .venv/bin/activate
```

### 3. Dependencies
The virtual environment is already pre-configured. If you need to re-install in another environment:
```powershell
pip install -r requirements.txt
```

---

## Usage Guide

### Run Tracking on Sample Video (ByteTrack)
```powershell
python main.py --source assets/real_traffic.mp4 --tracker bytetrack.yaml --save assets/output/tracked_result.mp4
```

### Run Tracking with BoT-SORT
```powershell
python main.py --source assets/real_traffic.mp4 --tracker botsort.yaml --save assets/output/tracked_botsort.mp4
```

### Run with Live Webcam
To switch input from video file to your live camera:
```powershell
python main.py --source 0 --conf 0.4
```
*Press `q` or `ESC` in the OpenCV display window at any time to quit.*

### Headless / Server Mode (No GUI display window)
```powershell
python main.py --source assets/real_traffic.mp4 --no-show --save assets/output/tracked_headless.mp4
```

---

## Command Line Arguments

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--source` | `str` | `assets/sample_video.mp4` | Path to video file or `0` for live webcam |
| `--model` | `str` | `yolov8n.pt` | YOLO model weights (`yolov8n.pt`, `yolov8s.pt`, etc.) |
| `--tracker` | `str` | `bytetrack.yaml` | MOT tracker: `bytetrack.yaml` or `botsort.yaml` |
| `--conf` | `float` | `0.35` | Minimum detection confidence threshold (0.0 – 1.0) |
| `--iou` | `float` | `0.5` | IoU threshold for Non-Maximum Suppression |
| `--classes` | `int...` | `None` | Filter specific COCO class IDs (e.g. `0` for person, `2` for car) |
| `--save` | `str` | `None` | Output file path to save annotated `.mp4` video |
| `--no-show` | `flag` | `False` | Run headless without displaying an interactive OpenCV window |

---

## Results & Demo

Pre-generated tracking videos are available in `assets/output/`:
- [`assets/output/tracked_real_traffic_bytetrack.mp4`](assets/output/tracked_real_traffic_bytetrack.mp4) (ByteTrack on traffic, 16.4 FPS)
- [`assets/output/tracked_real_traffic_botsort.mp4`](assets/output/tracked_real_traffic_botsort.mp4) (BoT-SORT on traffic, 12.4 FPS)

Refer to [`report.md`](report.md) for full benchmark metrics, occlusion testing, and limitation analysis.

---

## Author

Developed and maintained by **Nisarg Pawar**.
