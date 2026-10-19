"""
Interactive live webcam and MediaPipe hand tracking test.
Run this script to test your Mac webcam and verify real-time hand skeleton overlay.

Usage:
    python scripts/test_webcam_hud.py
Press 'q' or 'ESC' to exit.
"""

import cv2
import yaml
from pathlib import Path
from src.capture.camera import VideoCamera
from src.features.landmark_extractor import LandmarkExtractor


def main():
    config_path = Path("config/config.yaml")
    cam_index = 0
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
            cam_index = cfg.get("camera", {}).get("index", 0)

    print("Initializing camera and MediaPipe Hand Landmarker...")
    camera = VideoCamera(camera_index=cam_index, width=640, height=480, fps=30)
    extractor = LandmarkExtractor(model_path="models/hand_landmarker.task", mirror_input=True)

    if not camera.start():
        print("Error: Could not open webcam.")
        print("Please check that Camera access is granted to your Terminal/IDE in:")
        print("System Settings > Privacy & Security > Camera")
        return

    print("Webcam successfully opened! Press 'q' or 'ESC' in the video window to quit.")

    try:
        while True:
            ret, frame = camera.read_frame()
            if not ret or frame is None:
                continue

            # Extract dual-hand landmarks
            result, mirrored_frame = extractor.extract(frame)

            # Draw visual skeleton on frame
            annotated = extractor.draw_landmarks(mirrored_frame, result)

            # Draw HUD status info
            fps_text = f"FPS: {camera.fps:.1f}"
            status_text = []
            if result.has_left_hand:
                status_text.append("Left Hand: DETECTED")
            if result.has_right_hand:
                status_text.append("Right Hand: DETECTED")
            if not status_text:
                status_text.append("Show one or both hands to the camera")

            cv2.putText(annotated, fps_text, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            for i, line in enumerate(status_text):
                color = (0, 255, 255) if "DETECTED" in line else (180, 180, 180)
                cv2.putText(annotated, line, (20, 70 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            cv2.putText(annotated, "Press 'q' to Quit", (20, annotated.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("SignBridge - Webcam & Landmark Test", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Camera released.")


if __name__ == "__main__":
    main()
