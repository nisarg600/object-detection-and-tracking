"""CLI entrypoint for real-time YOLO and OpenCV multi-object detection and tracking.

Author: Nisarg Pawar
"""

import argparse
import os
import sys
import time
from pathlib import Path
import cv2

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.tracker import YOLOTracker


def parse_args():
    parser = argparse.ArgumentParser(
        description="Object Detection and Multi-Object Tracking with YOLO and OpenCV",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source",
        type=str,
        default="assets/sample_video.mp4",
        help="Path to video file or '0' for live webcam",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Pretrained YOLO model checkpoint",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack.yaml",
        choices=["bytetrack.yaml", "botsort.yaml"],
        help="Tracker configuration algorithm",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence detection threshold (0.0 to 1.0)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="IoU threshold for non-maximum suppression",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        type=int,
        default=None,
        help="Filter specific COCO class IDs (e.g. 0 for person, 2 for car)",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Output video file destination (e.g. assets/output/tracked_result.mp4)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Headless execution: do not open an interactive OpenCV window",
    )
    return parser.parse_args()


def draw_hud(frame, fps, active_count, total_count, tracker_name, model_name):
    """Draw a clean semi-transparent telemetry overlay on the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Telemetry HUD panel (top-left)
    cv2.rectangle(overlay, (10, 10), (320, 130), (20, 20, 20), -1)
    alpha = 0.65
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    # Text overlay
    header = f"YOLO MOT | {Path(model_name).stem}"
    tracker_info = f"Tracker: {Path(tracker_name).stem.upper()}"
    fps_info = f"FPS: {fps:.1f}"
    tracks_info = f"Active: {active_count} | Total IDs: {total_count}"

    cv2.putText(frame, header, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2)
    cv2.putText(frame, tracker_info, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
    cv2.putText(frame, fps_info, (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(frame, tracks_info, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 50), 1)


def main():
    args = parse_args()

    # Determine video source
    source_val = int(args.source) if args.source.isdigit() else args.source
    if isinstance(source_val, str) and not os.path.exists(source_val):
        print(f"[Error] Source video file '{source_val}' not found.")
        sys.exit(1)

    print(f"[Main] Opening video source: {source_val}...")
    cap = cv2.VideoCapture(source_val)

    if not cap.isOpened():
        print(f"[Error] Failed to open video source: {source_val}")
        sys.exit(1)

    # Extract video properties
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_input = cap.get(cv2.CAP_PROP_FPS)
    fps_input = fps_input if (fps_input and fps_input > 0) else 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[Main] Video resolution: {frame_width}x{frame_height} @ {fps_input:.1f} FPS (Total frames: {total_frames if total_frames > 0 else 'Live Stream'})")

    # Initialize video writer if requested
    writer = None
    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_path), fourcc, fps_input, (frame_width, frame_height))
        print(f"[Main] Saving annotated video to: {save_path}")

    # Initialize tracker
    tracker = YOLOTracker(
        model_name=args.model,
        tracker_type=args.tracker,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        classes=args.classes,
    )

    frame_count = 0
    start_time = time.time()
    prev_time = start_time

    window_name = f"Object Tracking ({args.tracker}) - Press 'q' to Quit"

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Main] End of video stream reached.")
                break

            frame_count += 1
            curr_time = time.time()
            instant_fps = 1.0 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0.0
            prev_time = curr_time

            # Track objects in frame
            annotated_frame, metadata = tracker.process_frame(frame)

            # Draw HUD
            draw_hud(
                annotated_frame,
                fps=instant_fps,
                active_count=metadata["active_tracks"],
                total_count=metadata["total_unique_tracks"],
                tracker_name=args.tracker,
                model_name=args.model,
            )

            # Write frame if saving
            if writer:
                writer.write(annotated_frame)

            # Display window unless headless
            if not args.no_show:
                cv2.imshow(window_name, annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:  # 'q' or ESC
                    print("[Main] User requested termination (pressed 'q').")
                    break

            if frame_count % 30 == 0:
                print(f"[Main] Processed {frame_count} frames | Active tracks: {metadata['active_tracks']} | Total tracks: {metadata['total_unique_tracks']}")

    except KeyboardInterrupt:
        print("[Main] Interrupted by user.")
    finally:
        total_time = time.time() - start_time
        avg_fps = frame_count / total_time if total_time > 0 else 0.0

        # Release resources
        cap.release()
        if writer:
            writer.release()
            print(f"[Main] Video saved successfully to: {args.save}")
        if not args.no_show:
            cv2.destroyAllWindows()

        print("=" * 60)
        print(" Tracking Execution Summary:")
        print(f" - Total frames processed: {frame_count}")
        print(f" - Elapsed time:           {total_time:.2f}s")
        print(f" - Average processing FPS: {avg_fps:.2f} FPS")
        print(f" - Total unique objects:   {len(tracker.unique_track_ids)}")
        print("=" * 60)


if __name__ == "__main__":
    main()
