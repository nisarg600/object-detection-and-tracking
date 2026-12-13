"""YOLO multi-object tracking module with ByteTrack and BoT-SORT support.

Author: Nisarg Pawar
"""

from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from ultralytics import YOLO


class YOLOTracker:
    """YOLO Object Tracker with ByteTrack / BoT-SORT support and trajectory visualization."""

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        tracker_type: str = "bytetrack.yaml",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.5,
        classes: Optional[List[int]] = None,
        trail_length: int = 30,
    ):
        """
        Initialize the YOLO tracker.

        Args:
            model_name: Path or name of the pretrained YOLO model (e.g., 'yolov8n.pt', 'yolo11n.pt').
            tracker_type: Tracker config ('bytetrack.yaml' or 'botsort.yaml').
            conf_threshold: Minimum detection confidence score (0.0 to 1.0).
            iou_threshold: IoU threshold for NMS.
            classes: Optional list of class IDs to filter detections (e.g., [0] for persons only).
            trail_length: Maximum number of historical center points to draw for trajectory trails.
        """
        self.model_name = model_name
        self.tracker_type = tracker_type
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.classes = classes
        self.trail_length = trail_length

        # Load YOLO model
        print(f"[YOLOTracker] Loading model '{self.model_name}' with tracker '{self.tracker_type}'...")
        self.model = YOLO(self.model_name)
        self.class_names = self.model.names

        # Trajectory history: track_id -> deque of (x, y) coordinates
        self.track_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=self.trail_length))

        # Overall tracking statistics
        self.unique_track_ids = set()

        # Generate distinct colors for classes/tracks
        np.random.seed(42)
        self.colors = np.random.randint(50, 255, size=(256, 3), dtype=np.uint8).tolist()

    def _get_color(self, idx: int) -> Tuple[int, int, int]:
        """Return a consistent BGR color tuple for a given ID."""
        color = self.colors[idx % len(self.colors)]
        return (int(color[0]), int(color[1]), int(color[2]))

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Run tracking on a single video frame and return annotated frame and metadata.

        Args:
            frame: Input BGR image from OpenCV VideoCapture.

        Returns:
            Tuple of:
                - annotated_frame: Frame with bounding boxes, IDs, labels, and trails drawn.
                - info_dict: Tracking statistics for telemetry/logging.
        """
        # Run YOLO tracking with persistence across consecutive frames
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_type,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.classes,
            verbose=False,
        )

        annotated_frame = frame.copy()
        current_active_ids = []
        detected_objects = []

        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes

            # Extract detections
            xyxy_boxes = boxes.xyxy.cpu().numpy() if boxes.xyxy is not None else []
            confidences = boxes.conf.cpu().numpy() if boxes.conf is not None else []
            class_ids = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else []
            track_ids = (
                boxes.id.cpu().numpy().astype(int)
                if boxes.id is not None
                else [None] * len(xyxy_boxes)
            )

            for box, conf, cls_id, track_id in zip(xyxy_boxes, confidences, class_ids, track_ids):
                x1, y1, x2, y2 = map(int, box)
                cls_name = self.class_names.get(cls_id, f"class_{cls_id}")

                if track_id is not None:
                    self.unique_track_ids.add(track_id)
                    current_active_ids.append(track_id)
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)
                    self.track_history[track_id].append((center_x, center_y))

                    # Color keyed by track ID for consistent tracking visual
                    box_color = self._get_color(track_id)
                    label_text = f"ID: {track_id} | {cls_name} {conf:.2f}"
                else:
                    box_color = (0, 200, 255)
                    label_text = f"{cls_name} {conf:.2f}"

                detected_objects.append({
                    "track_id": track_id,
                    "class": cls_name,
                    "confidence": float(conf),
                    "bbox": [x1, y1, x2, y2],
                })

                # Draw bounding box
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, 2)

                # Draw label banner
                (text_w, text_h), baseline = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                label_y1 = max(0, y1 - text_h - 8)
                label_y2 = y1
                cv2.rectangle(
                    annotated_frame,
                    (x1, label_y1),
                    (x1 + text_w + 10, label_y2),
                    box_color,
                    -1,
                )
                cv2.putText(
                    annotated_frame,
                    label_text,
                    (x1 + 5, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                # Draw trajectory trail if track_id exists
                if track_id is not None and len(self.track_history[track_id]) > 1:
                    points = list(self.track_history[track_id])
                    for i in range(1, len(points)):
                        thickness = int(np.sqrt(float(i + 1)) * 1.5)
                        cv2.line(annotated_frame, points[i - 1], points[i], box_color, thickness)

        metadata = {
            "active_tracks": len(current_active_ids),
            "total_unique_tracks": len(self.unique_track_ids),
            "detections": detected_objects,
        }

        return annotated_frame, metadata

    def reset(self):
        """Reset historical trajectories and unique tracking counters."""
        self.track_history.clear()
        self.unique_track_ids.clear()
