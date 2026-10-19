"""
Landmark extraction module for SignBridge.
Extracts 3D keypoints for Left and Right hands using MediaPipe Tasks Vision.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import urllib.request
import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 21 standard hand landmark connection pairs
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # Index
    (5, 9), (9, 10), (10, 11), (11, 12),      # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),    # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),   # Pinky
    (0, 17)                                   # Palm base
]

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


@dataclass
class LandmarkResult:
    """Container for extracted landmark vectors and hand presence metadata."""
    vector: np.ndarray             # Flattened (126,) array: [Left Hand (63), Right Hand (63)]
    has_left_hand: bool
    has_right_hand: bool
    left_hand_points: Optional[np.ndarray]   # (21, 3) or None
    right_hand_points: Optional[np.ndarray]  # (21, 3) or None


class LandmarkExtractor:
    """Extracts 21 3D landmarks per hand for Indian Sign Language (ISL)."""

    def __init__(
        self,
        model_path: str = "models/hand_landmarker.task",
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.5,
        mirror_input: bool = True,
    ):
        self.model_path = Path(model_path)
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.mirror_input = mirror_input

        self._ensure_model_exists()
        self._init_detector()

    def _ensure_model_exists(self) -> None:
        """Downloads the official Google MediaPipe hand landmarker model if missing."""
        if not self.model_path.exists():
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading MediaPipe model asset to {self.model_path}...")
            urllib.request.urlretrieve(MODEL_URL, self.model_path)
            print("Download completed.")

    def _init_detector(self) -> None:
        """Initializes the MediaPipe HandLandmarker instance."""
        base_options = python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=self.min_detection_confidence,
            min_hand_presence_confidence=self.min_tracking_confidence,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def extract(self, frame_bgr: np.ndarray) -> Tuple[LandmarkResult, np.ndarray]:
        """
        Extracts 3D landmarks for both hands from a camera frame.

        Args:
            frame_bgr: Input OpenCV frame (BGR format).

        Returns:
            Tuple of (LandmarkResult, processed_frame_bgr).
        """
        if self.mirror_input:
            frame_bgr = cv2.flip(frame_bgr, 1)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        detection = self.detector.detect(mp_image)

        left_points = None
        right_points = None

        if detection.hand_landmarks and detection.handedness:
            for hand_landmarks, handedness in zip(detection.hand_landmarks, detection.handedness):
                # In selfie mirror mode, handedness category name is reversed
                # MediaPipe returns 'Left' for visual left in mirrored view
                label = handedness[0].category_name
                coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)

                if label == "Left":
                    left_points = coords
                else:
                    right_points = coords

        # Flatten into 126-dimensional vector: Left (63) + Right (63)
        left_vec = left_points.flatten() if left_points is not None else np.zeros(63, dtype=np.float32)
        right_vec = right_points.flatten() if right_points is not None else np.zeros(63, dtype=np.float32)
        vector = np.concatenate([left_vec, right_vec]).astype(np.float32)

        result = LandmarkResult(
            vector=vector,
            has_left_hand=left_points is not None,
            has_right_hand=right_points is not None,
            left_hand_points=left_points,
            right_hand_points=right_points,
        )

        return result, frame_bgr

    @staticmethod
    def draw_landmarks(frame_bgr: np.ndarray, result: LandmarkResult) -> np.ndarray:
        """
        Draws hand skeletons and joints directly onto the frame.
        Left hand joints in Cyan, Right hand joints in Orange.
        """
        annotated = frame_bgr.copy()
        h, w, _ = annotated.shape

        for points, joint_color, bone_color in [
            (result.left_hand_points, (255, 255, 0), (200, 200, 0)),   # Cyan / Light blue
            (result.right_hand_points, (0, 165, 255), (0, 120, 220))   # Orange
        ]:
            if points is None:
                continue

            # Convert normalized (0-1) coordinates to pixel integers
            pixel_pts = [(int(pt[0] * w), int(pt[1] * h)) for pt in points]

            # Draw bones
            for start_idx, end_idx in HAND_CONNECTIONS:
                pt1 = pixel_pts[start_idx]
                pt2 = pixel_pts[end_idx]
                cv2.line(annotated, pt1, pt2, bone_color, 2, cv2.LINE_AA)

            # Draw joints
            for x, y in pixel_pts:
                cv2.circle(annotated, (x, y), 4, joint_color, -1, cv2.LINE_AA)
                cv2.circle(annotated, (x, y), 5, (255, 255, 255), 1, cv2.LINE_AA)

        return annotated
