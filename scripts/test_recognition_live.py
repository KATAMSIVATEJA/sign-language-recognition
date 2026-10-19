"""
Live real-time recognition test script for SignBridge.
Runs webcam capture, MediaPipe extraction, Random Forest classification,
temporal smoothing, and phrasebook expansion with on-screen HUD.

Usage:
    python scripts/test_recognition_live.py
Press 'q' or 'ESC' to exit.
"""

from pathlib import Path
import cv2
import numpy as np
import yaml

from src.capture.camera import VideoCamera
from src.features.landmark_extractor import LandmarkExtractor
from src.features.preprocessor import LandmarkPreprocessor
from src.recognition.classifier import SignClassifier
from src.recognition.smoothing import TemporalSmoother
from src.phrasebook.manager import PhrasebookManager


def main():
    print("=" * 60)
    print("SignBridge: Live Real-time ISL Recognition Test")
    print("=" * 60)

    # Initialize components
    camera = VideoCamera(camera_index=0, width=640, height=480, fps=30)
    extractor = LandmarkExtractor(model_path="models/hand_landmarker.task", mirror_input=True)
    classifier = SignClassifier()
    smoother = TemporalSmoother(window_size=7, debounce_frames=4)
    phrasebook = PhrasebookManager("data/phrases.json")

    if not classifier.is_loaded:
        print("Error: Trained model weights not found in 'models/'.")
        print("Please run 'python train.py' first.")
        return

    if not camera.start():
        print("Error: Could not open webcam. Check macOS System Settings > Privacy & Security > Camera.")
        return

    print("Webcam successfully opened! Press 'q' or 'ESC' to exit.")

    try:
        while True:
            ret, frame = camera.read_frame()
            if not ret or frame is None:
                continue

            # 1. Extract dual-hand landmarks
            result, mirrored_frame = extractor.extract(frame)

            # 2. Preprocess & Normalize
            norm_vector = LandmarkPreprocessor.normalize_vector(result.vector)

            # 3. Classify with Confidence
            raw_prediction = classifier.predict(norm_vector, top_k=3)

            # 4. Temporal Smoothing & Debouncing
            prediction = smoother.update(raw_prediction)

            # 5. Expand Phrase
            expanded_phrase = phrasebook.get_phrase(prediction.label)

            # 6. Render HUD
            annotated = extractor.draw_landmarks(mirrored_frame, result)
            h, w, _ = annotated.shape

            # Top HUD banner (Dark translucent bar)
            overlay = annotated.copy()
            cv2.rectangle(overlay, (0, 0), (w, 110), (20, 20, 20), -1)
            # Bottom banner for phrasebook expansion
            cv2.rectangle(overlay, (0, h - 60), (w, h), (15, 15, 15), -1)
            cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)

            # Status colors
            if prediction.status == "CONFIDENT":
                status_color = (0, 255, 0)       # Green
            elif prediction.status == "UNCERTAIN":
                status_color = (0, 200, 255)     # Amber / Yellow
            else:
                status_color = (140, 140, 140)   # Gray

            # Draw Label & Confidence
            label_text = f"Sign: {prediction.label}"
            conf_text = f"Confidence: {prediction.confidence * 100:.1f}% [{prediction.status}]"
            fps_text = f"FPS: {camera.fps:.1f}"

            cv2.putText(annotated, label_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
            cv2.putText(annotated, conf_text, (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
            cv2.putText(annotated, fps_text, (w - 130, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # Draw Confidence Bar
            bar_x, bar_y, bar_w, bar_h = 20, 85, 280, 12
            cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), 1)
            filled_w = int(bar_w * min(1.0, max(0.0, prediction.confidence)))
            cv2.rectangle(annotated, (bar_x, bar_y), (bar_x + filled_w, bar_y + bar_h), status_color, -1)

            # Top candidates on right side
            if prediction.top_candidates and prediction.status != "UNKNOWN":
                cand_texts = [f"{lbl} ({prob*100:.0f}%)" for lbl, prob in prediction.top_candidates[:3]]
                cand_str = " | ".join(cand_texts)
                cv2.putText(annotated, f"Top: {cand_str}", (320, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # Draw Expanded Phrase at the bottom
            cv2.putText(annotated, f"Phrasebook: \"{expanded_phrase}\"", (20, h - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            cv2.imshow("SignBridge - Real-Time ISL Communication Assistant", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Camera released.")


if __name__ == "__main__":
    main()
