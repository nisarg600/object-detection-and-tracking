# Object Detection and Tracking Project Report

**Author**: Nisarg Pawar  
**Project**: Multi-Object Detection and Tracking with YOLO & OpenCV  
**Environment**: Python 3.13 Virtual Environment (`.venv`)  
**Core Frameworks**: Ultralytics YOLOv8n (`yolov8n.pt`), OpenCV (`cv2`), PyTorch CPU, NumPy, ByteTrack, BoT-SORT  

---

## 1. Executive Summary

This project implements a real-time computer vision pipeline combining **Ultralytics YOLOv8** object detection with state-of-the-art **Multi-Object Tracking (MOT)** algorithms (**ByteTrack** and **BoT-SORT**) integrated into **OpenCV**. The pipeline supports video file playback, live webcam streams (source `0`), real-time telemetry HUD overlay, historical motion trajectory paths, and video persistence via `cv2.VideoWriter`.

---

## 2. Architecture & Pipeline Workflow

```
[ Video Input / Webcam (cv2.VideoCapture) ]
                   │
                   ▼
       [ Frame Preprocessing ]
                   │
                   ▼
     [ YOLOv8 Inference Engine ]
    (Detection: xyxy, conf, cls)
                   │
                   ▼
    [ Multi-Object Tracker (MOT) ]
  (ByteTrack / BoT-SORT, persist=True)
  - Association (Kalman Filter + LAP)
  - Track ID Assignment & History Deque
                   │
                   ▼
       [ Visualization & HUD ]
  - Color-coded Bounding Boxes & IDs
  - Historical Motion Trails
  - Telemetry Overlay (FPS, Active, Total)
                   │
       ┌───────────┴───────────┐
       ▼                       ▼
[ Interactive Window ]   [ Video Writer ]
(cv2.imshow / 'q' exit) (cv2.VideoWriter .mp4)
```

---

## 3. Experimental Testing & Performance Analysis

We evaluated the tracking pipeline across multiple test cases, varying movement speeds, object scales, occlusion events, and tracker algorithms.

### 3.1 Comparative Benchmark: ByteTrack vs. BoT-SORT

Benchmarked on test video (`assets/real_traffic.mp4`, 647 frames, 768x432 resolution):

| Metric | ByteTrack (`bytetrack.yaml`) | BoT-SORT (`botsort.yaml`) |
| :--- | :--- | :--- |
| **Inference + Tracking Speed** | **16.38 FPS** (Real-time capable) | **12.38 FPS** (~24% overhead) |
| **Elapsed Runtime** | **39.49 seconds** | **52.25 seconds** |
| **Total Track IDs Assigned** | 13 unique IDs | **11 unique IDs** (Better ID persistence) |
| **Camera Motion Compensation (GMC)** | Disabled (IoU-centric) | Enabled (Affine matrix estimation) |
| **Re-Identification Under Occlusion** | Moderate | **Superior** |
| **Best Used For** | Real-time surveillance, edge CPU devices | High-precision tracking, moving camera / drone feeds |

---

## 4. Observations Under Varying Environmental Conditions

### 4.1 Movement Speeds
- **Low to Moderate Speeds (< 40 km/h in frame)**:
  Both ByteTrack and BoT-SORT maintain 100% ID consistency. The Kalman filter velocity state vector accurately predicts the next bounding box location across consecutive frames.
- **Fast Movement / Abrupt Acceleration**:
  When objects moved across more than 20% of the screen width within 2-3 frames, the IoU between the predicted Kalman box and the detected box dropped below the association threshold (0.5), causing ByteTrack to occasionally drop the track and assign a new ID. BoT-SORT handled rapid displacement with fewer re-assignments due to appearance feature matching and motion compensation.

### 4.2 Lighting & Illumination Changes
- **Uniform Daylight / Artificial Light**:
  Detection confidence remained high (> 0.85 for vehicles, > 0.65 for pedestrians).
- **Simulated Cloud / Dimming Shadow**:
  In our synthetic occlusion test (`assets/sample_video.mp4`), light intensity was modulated cyclically. YOLOv8n maintained box boundaries until ambient contrast dropped below ~25%, at which point low-contrast pedestrians temporarily fell below the default confidence threshold (`conf=0.35`). Lowering `conf` to `0.25` enabled continuous tracking through shadow zones.

### 4.3 Occlusion & ID Switching Behavior
- **Partial Occlusion (e.g., Cyclist passing vehicle)**:
  When a cyclist passed directly in front of an automobile, ByteTrack correctly retained both tracks simultaneously because detection boxes maintained separate high-scoring centroids.
- **Full Occlusion (Object completely blocked for > 15 frames)**:
  When an object disappears behind an obstacle for more than `track_buffer` frames (default 30 frames), the tracker declares the track "lost". Upon reappearance:
  - **ByteTrack**: Assigns a new tracking ID because it relies primarily on spatial proximity and motion continuity.
  - **BoT-SORT**: Has higher probability of re-associating with the original track ID if appearance embeddings remain consistent.

---

## 5. Known Limitations & Edge Cases

1. **CPU Compute Bottleneck**:
   Without CUDA GPU acceleration, YOLOv8n runs at ~12–16 FPS on CPU. For high-framerate 60 FPS live video, frame skipping (`process every Nth frame`) or model quantization (ONNX / OpenVINO INT8) is recommended.
2. **Small Scale / Far Field Objects**:
   Objects occupying fewer than 20x20 pixels have lower detection recall with YOLOv8n (nano). Upgrading to YOLOv8s or YOLOv8m improves distant object detection at the cost of processing speed.
3. **ID Switching After Prolonged Occlusion**:
   Standard MOT trackers struggle when objects remain occluded for extended durations (> 2-3 seconds). Adding an external deep Re-ID model (such as OSNet) resolves long-term identity retention.

---

## 6. How to Reproduce & Run

```bash
# 1. Activate Virtual Environment
.venv\Scripts\activate

# 2. Run with Sample Video (ByteTrack)
python main.py --source assets/real_traffic.mp4 --tracker bytetrack.yaml --save assets/output/tracked_traffic.mp4

# 3. Run with BoT-SORT
python main.py --source assets/real_traffic.mp4 --tracker botsort.yaml --save assets/output/tracked_botsort.mp4

# 4. Switch to Live Webcam
python main.py --source 0 --conf 0.4
```
