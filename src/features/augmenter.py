"""
Data augmentation module for SignBridge landmark vectors.
Multiplies training data by applying 3D rotations, scale jitter, and joint noise.
"""

from typing import List
import numpy as np


class LandmarkAugmenter:
    """Applies realistic geometric transformations to hand landmark vectors."""

    def __init__(
        self,
        max_rotation_degrees: float = 12.0,
        scale_jitter_range: float = 0.12,
        noise_std: float = 0.008,
    ):
        self.max_rotation_rad = np.radians(max_rotation_degrees)
        self.scale_jitter = scale_jitter_range
        self.noise_std = noise_std

    def _augment_hand(self, hand_21x3: np.ndarray) -> np.ndarray:
        """Augments a single 21x3 hand landmark array."""
        if np.all(hand_21x3 == 0):
            return hand_21x3.copy()

        augmented = hand_21x3.copy()

        # 1. Random 2D in-plane rotation around the wrist (point 0)
        angle = np.random.uniform(-self.max_rotation_rad, self.max_rotation_rad)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        rot_matrix = np.array([
            [cos_a, -sin_a],
            [sin_a,  cos_a]
        ], dtype=np.float32)

        wrist_xy = augmented[0, :2]
        augmented[:, :2] = (augmented[:, :2] - wrist_xy) @ rot_matrix.T + wrist_xy

        # 2. Random scale jitter
        scale = np.random.uniform(1.0 - self.scale_jitter, 1.0 + self.scale_jitter)
        wrist = augmented[0]
        augmented = wrist + (augmented - wrist) * scale

        # 3. Subtle Gaussian jitter (joint trembling)
        noise = np.random.normal(0, self.noise_std, size=augmented.shape).astype(np.float32)
        # Keep wrist locked at its position
        noise[0] = 0.0
        augmented += noise

        return augmented.astype(np.float32)

    def augment_vector(self, vector_126: np.ndarray, num_samples: int = 5) -> List[np.ndarray]:
        """
        Generates augmented variations from a single 126-dimensional landmark vector.

        Args:
            vector_126: Original normalized landmark vector (126,).
            num_samples: Number of augmented variations to generate.

        Returns:
            List of augmented 126-dimensional vectors including the original.
        """
        if len(vector_126) != 126:
            raise ValueError(f"Expected vector of shape (126,), got {vector_126.shape}")

        results = [vector_126.copy()]
        left_raw = vector_126[:63].reshape((21, 3))
        right_raw = vector_126[63:].reshape((21, 3))

        for _ in range(num_samples):
            aug_left = self._augment_hand(left_raw).flatten()
            aug_right = self._augment_hand(right_raw).flatten()
            aug_vec = np.concatenate([aug_left, aug_right]).astype(np.float32)
            results.append(aug_vec)

        return results
