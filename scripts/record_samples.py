"""
Dataset recording utility for SignBridge.
Allows teammates to record normalized ISL landmark samples directly from their webcam.

Usage:
    python scripts/record_samples.py
"""

import time
from pathlib import Path
from typing import List
import cv2
import numpy as np
import pandas as pd
import yaml

from src.capture.camera import VideoCamera
from src.features.landmark_extractor import LandmarkExtractor
from src.features.preprocessor import LandmarkPreprocessor


def load_vocabulary() -> List[str]:
    """Loads vocabulary from config/config.yaml."""
    cfg_path = Path("config/config.yaml")
    if not cfg_path.exists():
        return ["Namaste", "Water", "Food", "Help", "Yes", "No"]

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    vocab = []
    vocab_dict = cfg.get("vocabulary", {})
    for category, signs in vocab_dict.items():
        if isinstance(signs, list):
            vocab.extend(signs)
    return vocab


def main():
    vocabulary = load_vocabulary()
    print("=" * 60)
    print("SignBridge: Indian Sign Language Dataset Recorder")
    print("=" * 60)
    print("Available vocabulary:")
    for i, sign in enumerate(vocabulary, 1):
        print(f"  {i:2d}. {sign}")

    while True:
        try:
            choice = input(f"\nEnter sign number to record (1-{len(vocabulary)}) or 'q' to quit: ").strip()
            if choice.lower() == 'q':
                return
            idx = int(choice) - 1
            if 0 <= idx < len(vocabulary):
                target_sign = vocabulary[idx]
                break
            print("Invalid choice, please try again.")
        except ValueError:
            print("Please enter a valid number.")

    samples_to_record = 30
    user_input_samples = input(f"Enter number of samples to record [default {samples_to_record}]: ").strip()
    if user_input_samples.isdigit() and int(user_input_samples) > 0:
        samples_to_record = int(user_input_samples)

    print(f"\nTarget sign: '{target_sign}'")
    print(f"Target count: {samples_to_record} samples")
    print("\nStarting camera. Position your hands in front of the webcam...")

    camera = VideoCamera(camera_index=0, width=640, height=480, fps=30)
    extractor = LandmarkExtractor(model_path="models/hand_landmarker.task", mirror_input=True)

    if not camera.start():
        print("Error: Could not open camera. Please verify permissions in macOS System Settings.")
        return

    # Countdown phase
    countdown_seconds = 3
    start_countdown = time.time()
    while time.time() - start_countdown < countdown_seconds:
        ret, frame = camera.read_frame()
        if not ret or frame is None:
            continue
        result, mirrored = extractor.extract(frame)
        annotated = extractor.draw_landmarks(mirrored, result)

        remaining = int(countdown_seconds - (time.time() - start_countdown) + 1)
        cv2.putText(annotated, f"Get Ready to sign: '{target_sign}'", (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(annotated, f"Starting in: {remaining}", (40, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 3)
        cv2.imshow("SignBridge Recorder", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            camera.release()
            cv2.destroyAllWindows()
            return

    # Recording phase
    collected_samples = []
    print(f"\nRecording {target_sign}... Hold the sign gesture steady!")

    while len(collected_samples) < samples_to_record:
        ret, frame = camera.read_frame()
        if not ret or frame is None:
            continue

        result, mirrored = extractor.extract(frame)
        annotated = extractor.draw_landmarks(mirrored, result)

        # Only accept frames where at least one hand is detected
        if result.has_left_hand or result.has_right_hand:
            norm_vector = LandmarkPreprocessor.normalize_vector(result.vector)
            collected_samples.append(norm_vector)
            status_color = (0, 255, 0)
            status_msg = f"RECORDING: {len(collected_samples)} / {samples_to_record}"
        else:
            status_color = (0, 0, 255)
            status_msg = "HAND NOT DETECTED - Show hands to camera"

        cv2.putText(annotated, f"Sign: '{target_sign}'", (40, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        cv2.putText(annotated, status_msg, (40, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        cv2.imshow("SignBridge Recorder", annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Recording aborted by user.")
            break

    camera.release()
    cv2.destroyAllWindows()

    if collected_samples:
        output_dir = Path("data/raw")
        output_dir.mkdir(parents=True, exist_ok=True)
        dataset_csv_path = output_dir / "dataset.csv"

        # Construct dataframe with 126 coordinate columns + label
        col_names = [f"feat_{i}" for i in range(126)]
        df_new = pd.DataFrame(collected_samples, columns=col_names)
        df_new["label"] = target_sign
        df_new["timestamp"] = int(time.time())

        if dataset_csv_path.exists():
            df_new.to_csv(dataset_csv_path, mode="a", header=False, index=False)
        else:
            df_new.to_csv(dataset_csv_path, mode="w", header=True, index=False)

        print(f"\nSuccessfully recorded and appended {len(collected_samples)} samples to {dataset_csv_path}!")
    else:
        print("No samples recorded.")


if __name__ == "__main__":
    main()
