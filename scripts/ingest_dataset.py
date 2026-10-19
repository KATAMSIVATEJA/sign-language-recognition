"""
Universal Dataset Ingestion Script for SignBridge.
Converts any external folder of ISL sign images or videos into normalized MediaPipe coordinate CSVs.

Expected Directory Structure:
    data/external/
        ├── Namaste/
        │   ├── 001.jpg
        │   └── 002.jpg
        ├── Water/
        │   ├── 001.jpg
        │   └── 002.jpg
        ...

Usage:
    python scripts/ingest_dataset.py --input data/external --output data/raw/dataset.csv --augment 3
"""

import argparse
from pathlib import Path
import time
import cv2
import numpy as np
import pandas as pd

from src.features.landmark_extractor import LandmarkExtractor
from src.features.preprocessor import LandmarkPreprocessor
from src.features.augmenter import LandmarkAugmenter

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def process_image(img_path: Path, extractor: LandmarkExtractor) -> tuple:
    """Reads image and extracts landmark vector."""
    img = cv2.imread(str(img_path))
    if img is None:
        return None, False

    result, _ = extractor.extract(img)
    if result.has_left_hand or result.has_right_hand:
        norm_vec = LandmarkPreprocessor.normalize_vector(result.vector)
        return norm_vec, True
    return None, False


def main():
    parser = argparse.ArgumentParser(description="Ingest external ISL image/video dataset into landmark coordinates.")
    parser.add_argument("--input", type=str, default="data/external", help="Path to raw dataset folder")
    parser.add_argument("--output", type=str, default="data/raw/dataset.csv", help="Output CSV path")
    parser.add_argument("--augment", type=int, default=3, help="Number of augmented variations per sample")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        print(f"Error: Input directory '{input_dir}' does not exist.")
        print(f"Create '{input_dir}' and place your downloaded sign folders inside it.")
        return

    print("Initializing MediaPipe Hand Landmarker and Augmentation Engine...")
    extractor = LandmarkExtractor(model_path="models/hand_landmarker.task", mirror_input=False)
    augmenter = LandmarkAugmenter()

    # Find class subdirectories
    subdirs = [p for p in input_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]
    if not subdirs:
        print(f"No class folders found in '{input_dir}'.")
        print("Expected structure: data/external/<SIGN_NAME>/image.jpg")
        return

    print(f"Found {len(subdirs)} sign classes to ingest.")
    all_rows = []
    total_images_processed = 0
    hands_detected_count = 0

    start_time = time.time()

    for dir_idx, class_dir in enumerate(subdirs, 1):
        sign_label = class_dir.name
        img_files = [f for f in class_dir.iterdir() if f.suffix.lower() in SUPPORTED_IMAGE_EXTS]
        print(f"[{dir_idx}/{len(subdirs)}] Ingesting class '{sign_label}' ({len(img_files)} images)...")

        for img_file in img_files:
            total_images_processed += 1
            norm_vector, detected = process_image(img_file, extractor)

            if detected and norm_vector is not None:
                hands_detected_count += 1
                # Generate augmented samples
                variations = augmenter.augment_vector(norm_vector, num_samples=args.augment)
                for var_vec in variations:
                    all_rows.append((var_vec, sign_label))

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("Ingestion Summary:")
    print(f"  Total Images Processed: {total_images_processed}")
    print(f"  Hands Detected:         {hands_detected_count} ({(hands_detected_count/max(1, total_images_processed))*100:.1f}%)")
    print(f"  Total Training Samples: {len(all_rows)} (with {args.augment}x augmentation)")
    print(f"  Elapsed Time:           {elapsed:.1f} seconds")
    print("=" * 60)

    if all_rows:
        col_names = [f"feat_{i}" for i in range(126)]
        vectors = [r[0] for r in all_rows]
        labels = [r[1] for r in all_rows]

        df = pd.DataFrame(vectors, columns=col_names)
        df["label"] = labels
        df["timestamp"] = int(time.time())

        # If file exists, append; otherwise create
        if output_path.exists():
            df.to_csv(output_path, mode="a", header=False, index=False)
            print(f"Appended samples to {output_path}")
        else:
            df.to_csv(output_path, mode="w", header=True, index=False)
            print(f"Saved complete dataset to {output_path}")
    else:
        print("Warning: No hand landmarks were extracted. Ensure input images show clear hand gestures.")


if __name__ == "__main__":
    main()
