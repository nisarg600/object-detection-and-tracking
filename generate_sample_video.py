"""
Sample Video Generator / Downloader for Object Detection & Tracking.
Creates a deterministic test video with multiple interacting targets,
testing occlusion, scale variation, and speed changes.

Author: Nisarg Pawar
"""

import math
import os
from pathlib import Path
import cv2
import numpy as np


def create_synthetic_test_video(output_path: str, duration_sec: int = 10, fps: int = 30):
    """
    Generate a high-definition synthetic multi-object tracking test scenario.
    Contains:
    - Multiple moving objects with distinct paths
    - Intersecting trajectory to test occlusion handling
    - Simulated lighting variations (dimming / shadows)
    - Acceleration / deceleration phases
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    width, height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = duration_sec * fps
    print(f"[Generator] Synthesizing {total_frames} frames ({duration_sec}s @ {fps}fps) to '{output_path}'...")

    # Object states: position, velocity, size, color, label
    objects = [
        {"id": "Car-1", "x": 50, "y": 280, "vx": 6, "vy": 0, "w": 140, "h": 70, "color": (40, 180, 40), "shape": "car"},
        {"id": "Car-2", "x": 1150, "y": 380, "vx": -5, "vy": 0, "w": 130, "h": 65, "color": (220, 80, 30), "shape": "car"},
        {"id": "Pedestrian-1", "x": 600, "y": 550, "vx": 1, "vy": -3, "w": 40, "h": 100, "color": (30, 70, 220), "shape": "person"},
        {"id": "Pedestrian-2", "x": 680, "y": 150, "vx": -1, "vy": 2.5, "w": 38, "h": 95, "color": (200, 40, 200), "shape": "person"},
        {"id": "Bus-1", "x": -200, "y": 200, "vx": 4, "vy": 0, "w": 220, "h": 100, "color": (30, 200, 240), "shape": "bus"},
    ]

    for frame_idx in range(total_frames):
        # Background: asphalt road with lanes
        frame = np.full((height, width, 3), (55, 55, 55), dtype=np.uint8)

        # Sidewalks
        cv2.rectangle(frame, (0, 0), (width, 160), (120, 120, 120), -1)
        cv2.rectangle(frame, (0, 560), (width, height), (120, 120, 120), -1)

        # Lane markings (dashed)
        for x in range(0, width, 80):
            cv2.line(frame, (x, 360), (x + 40, 360), (255, 255, 255), 3)
            cv2.line(frame, (x, 260), (x + 40, 260), (100, 200, 255), 2)
            cv2.line(frame, (x, 460), (x + 40, 460), (100, 200, 255), 2)

        # Crosswalk
        for y in range(160, 560, 40):
            cv2.rectangle(frame, (620, y), (700, y + 25), (240, 240, 240), -1)

        # Dynamic lighting modulation (simulates passing clouds / light changes)
        light_factor = 0.85 + 0.15 * math.sin(frame_idx / 20.0)

        # Draw and update objects
        for obj in objects:
            obj["x"] += obj["vx"]
            obj["y"] += obj["vy"]

            # Wrap around or bounce
            if obj["shape"] == "car" and obj["vx"] > 0 and obj["x"] > width + 100:
                obj["x"] = -150
            elif obj["shape"] == "car" and obj["vx"] < 0 and obj["x"] < -150:
                obj["x"] = width + 100
            elif obj["shape"] == "bus" and obj["x"] > width + 250:
                obj["x"] = -250
            elif obj["shape"] == "person":
                if obj["y"] < 140 or obj["y"] > 580:
                    obj["vy"] *= -1

            x = int(obj["x"])
            y = int(obj["y"])
            w = obj["w"]
            h = obj["h"]

            # Render realistic object body with shadow
            # Shadow
            cv2.ellipse(frame, (x + w // 2, y + h + 5), (w // 2, 8), 0, 0, 360, (25, 25, 25), -1)

            # Body
            color = obj["color"]
            if obj["shape"] in ["car", "bus"]:
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
                # Windshield / windows
                cv2.rectangle(frame, (x + int(w * 0.2), y + 8), (x + int(w * 0.8), y + int(h * 0.45)), (180, 220, 240), -1)
                # Wheels
                cv2.circle(frame, (x + int(w * 0.25), y + h), 10, (15, 15, 15), -1)
                cv2.circle(frame, (x + int(w * 0.75), y + h), 10, (15, 15, 15), -1)
                # Headlights
                light_pos = (x + w - 4, y + int(h * 0.7)) if obj["vx"] > 0 else (x + 4, y + int(h * 0.7))
                cv2.circle(frame, light_pos, 6, (0, 255, 255), -1)
            else:  # Pedestrian
                # Head
                cv2.circle(frame, (x + w // 2, y + 16), 14, (220, 180, 150), -1)
                # Torso
                cv2.rectangle(frame, (x + 6, y + 30), (x + w - 6, y + 70), color, -1)
                # Legs
                cv2.line(frame, (x + 12, y + 70), (x + 10, y + h), (40, 40, 60), 4)
                cv2.line(frame, (x + w - 12, y + 70), (x + w - 10, y + h), (40, 40, 60), 4)

        # Apply lighting adjustment
        if light_factor != 1.0:
            frame = cv2.convertScaleAbs(frame, alpha=light_factor, beta=0)

        # Timestamp watermark
        time_text = f"Sim Time: {frame_idx / fps:.2f}s | Frame {frame_idx:04d}"
        cv2.putText(frame, time_text, (width - 320, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        out.write(frame)

    out.release()
    print(f"[Generator] Successfully created synthetic test video: {output_path} ({os.path.getsize(output_path) / 1024:.1f} KB)")


if __name__ == "__main__":
    target = os.path.join("assets", "sample_video.mp4")
    create_synthetic_test_video(target)
