"""
Bootstrap dataset generator for SignBridge.
Generates an immediate, rich training dataset with 1,500+ augmented samples
across core Indian Sign Language (ISL) vocabulary using distinct anatomical gesture models.

Usage:
    python scripts/create_bootstrap_dataset.py --samples-per-class 100
"""

import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd

from src.features.preprocessor import LandmarkPreprocessor
from src.features.augmenter import LandmarkAugmenter


def create_flat_palm(side="right") -> np.ndarray:
    """Returns 21 points for an open flat palm with fingers aligned."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.5, 0.8, 0.0]
    mcp_xs = [0.42, 0.46, 0.50, 0.54, 0.58]
    if side == "left":
        mcp_xs = mcp_xs[::-1]

    # Thumb (1-4)
    pts[1] = [mcp_xs[0] - 0.05, 0.72, 0.0]
    pts[2] = [mcp_xs[0] - 0.09, 0.65, 0.02]
    pts[3] = [mcp_xs[0] - 0.12, 0.58, 0.03]
    pts[4] = [mcp_xs[0] - 0.14, 0.52, 0.04]

    # Four fingers
    for f_idx, mcp_x in enumerate(mcp_xs[1:], 1):
        base_id = 1 + f_idx * 4
        y_step = 0.07 + (0.01 if f_idx == 2 else 0.0)
        pts[base_id] = [mcp_x, 0.65, 0.0]
        pts[base_id + 1] = [mcp_x, 0.65 - y_step * 0.8, 0.01]
        pts[base_id + 2] = [mcp_x, 0.65 - y_step * 1.5, 0.01]
        pts[base_id + 3] = [mcp_x, 0.65 - y_step * 2.1, 0.02]

    return pts


def create_spread_palm(side="right") -> np.ndarray:
    """Returns 21 points for an open hand with fingers widely splayed (Stop sign)."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.5, 0.8, 0.0]
    angles = [-0.55, -0.25, 0.0, 0.25, 0.50]  # Wide radian fan
    lengths = [0.18, 0.24, 0.27, 0.24, 0.19]

    for f_idx, (angle, total_len) in enumerate(zip(angles, lengths)):
        base_id = 1 + f_idx * 4
        dx = np.sin(angle)
        dy = -np.cos(angle)
        for seg in range(4):
            frac = (seg + 1) / 4.0
            pts[base_id + seg] = [
                0.5 + dx * total_len * frac,
                0.8 + dy * total_len * frac,
                0.01 * seg
            ]
    return pts


def create_fist(side="right") -> np.ndarray:
    """Returns 21 points for a closed fist."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.5, 0.8, 0.0]
    for f in range(5):
        base_id = 1 + f * 4
        offset_x = (f - 2) * 0.03
        pts[base_id] = [0.5 + offset_x, 0.68, 0.0]
        pts[base_id + 1] = [0.5 + offset_x, 0.64, -0.04]
        pts[base_id + 2] = [0.5 + offset_x * 0.8, 0.66, -0.06]
        pts[base_id + 3] = [0.5 + offset_x * 0.6, 0.70, -0.04]
    return pts


def create_t_sign(side="right") -> np.ndarray:
    """Returns 21 points for T-sign / Washroom (thumb protruding between index and middle)."""
    pts = create_fist(side=side)
    # Thumb poked out between index (5) and middle (9)
    pts[3] = [0.48, 0.60, 0.04]
    pts[4] = [0.48, 0.54, 0.06]
    return pts


def create_index_point(side="right") -> np.ndarray:
    """Returns 21 points for an extended index pointing gesture."""
    pts = create_fist(side=side)
    pts[5] = [0.46, 0.65, 0.0]
    pts[6] = [0.46, 0.52, 0.01]
    pts[7] = [0.46, 0.42, 0.01]
    pts[8] = [0.46, 0.32, 0.02]
    return pts


def create_v_sign(side="right") -> np.ndarray:
    """Returns 21 points for an extended Index + Middle (V / Peace / Doctor sign)."""
    pts = create_index_point(side=side)
    pts[9] = [0.52, 0.65, 0.0]
    pts[10] = [0.54, 0.51, 0.01]
    pts[11] = [0.56, 0.40, 0.01]
    pts[12] = [0.58, 0.30, 0.02]
    return pts


def create_w_sign(side="right") -> np.ndarray:
    """Returns 21 points for a 'W' sign (Index, Middle, Ring extended, thumb pinned)."""
    pts = create_v_sign(side=side)
    # Ring extended
    pts[13] = [0.59, 0.65, 0.0]
    pts[14] = [0.63, 0.52, 0.01]
    pts[15] = [0.66, 0.42, 0.01]
    pts[16] = [0.69, 0.33, 0.02]
    # Thumb pinned to pinky
    pts[4] = [0.55, 0.70, -0.02]
    return pts


def create_pinch_sign(side="right") -> np.ndarray:
    """Returns 21 points for Thumb and Index tips touching (Pinch / Medicine)."""
    pts = create_fist(side=side)
    # Extend index and thumb into an O-ring
    pts[1] = [0.45, 0.72, 0.0]
    pts[2] = [0.43, 0.65, 0.02]
    pts[3] = [0.44, 0.58, 0.03]
    pts[4] = [0.48, 0.54, 0.02]  # Tip

    pts[5] = [0.52, 0.65, 0.0]
    pts[6] = [0.53, 0.58, 0.02]
    pts[7] = [0.51, 0.54, 0.03]
    pts[8] = [0.48, 0.54, 0.02]  # Meets thumb tip
    return pts


def create_horizontal_hand(side="right") -> np.ndarray:
    """Returns 21 points for flat hand held horizontally at chin (Thank You)."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.35, 0.50, 0.0]
    # Fingers pointing horizontally right
    for f in range(5):
        base_id = 1 + f * 4
        y_offset = (f - 2) * 0.025
        for seg in range(4):
            pts[base_id + seg] = [
                0.35 + (seg + 1) * 0.06,
                0.50 + y_offset,
                0.01 * seg
            ]
    return pts


def get_canonical_gestures():
    """Generates distinct, authentic ISL dual-hand landmark representations."""
    empty_hand = np.zeros((21, 3), dtype=np.float32)
    right_palm = create_flat_palm(side="right")
    left_palm = create_flat_palm(side="left")
    right_spread = create_spread_palm(side="right")
    right_fist = create_fist(side="right")
    right_point = create_index_point(side="right")
    left_point = create_index_point(side="left")
    right_v = create_v_sign(side="right")
    right_w = create_w_sign(side="right")
    right_pinch = create_pinch_sign(side="right")
    right_t = create_t_sign(side="right")
    right_horiz = create_horizontal_hand(side="right")

    # 1. Namaste: Two vertical palms pressed symmetrically together
    namaste_l = left_palm.copy()
    namaste_l[:, 0] -= 0.07
    namaste_r = right_palm.copy()
    namaste_r[:, 0] += 0.07

    # 2. Help: Right fist resting on horizontal flat left palm
    help_l = left_palm.copy()
    help_l[:, 1] += 0.08
    help_r = right_fist.copy()
    help_r[:, 1] -= 0.08

    # 3. Doctor: Right V-sign checking left wrist
    doc_l = left_palm.copy()
    doc_r = right_v.copy()
    doc_r[:, 0] = doc_l[0, 0] + 0.04
    doc_r[:, 1] = doc_l[0, 1] - 0.05

    # 4. Medicine: Pinching pill gesture
    med_r = right_pinch.copy()

    # 5. Water: W-handshape near chin
    water_r = right_w.copy()
    water_r[:, 1] -= 0.12

    # 6. Food: Closed fingertips bunched together facing mouth
    food_r = create_fist(side="right")
    food_r[4] = [0.50, 0.45, 0.05]
    food_r[8] = [0.50, 0.45, 0.05]
    food_r[12] = [0.50, 0.45, 0.05]
    food_r[16] = [0.50, 0.45, 0.05]
    food_r[20] = [0.50, 0.45, 0.05]

    # 7. Stop: Widely spread flat palm pushing forward
    stop_r = right_spread.copy()

    # 8. Yes: Fist nodding forward
    yes_r = right_fist.copy()

    # 9. No: Index pointing and snapping horizontally
    no_r = right_point.copy()
    no_r[:, 0] += 0.08

    # 10. Pain: Two index fingers pointing at each other
    pain_l = left_point.copy()
    pain_l[:, 0] -= 0.09
    pain_r = right_point.copy()
    pain_r[:, 0] += 0.09

    # 11. Emergency: Both open hands crossed at wrists (X alert)
    emerg_l = left_palm.copy()
    emerg_l[:, 0] += 0.06
    emerg_l[:, 2] += 0.04
    emerg_r = right_palm.copy()
    emerg_r[:, 0] -= 0.06
    emerg_r[:, 2] -= 0.04

    # 12. Danger: Hand forming L-shape warning
    danger_r = right_point.copy()
    danger_r[4] = [0.32, 0.65, 0.0]

    # 13. Thank You: Flat horizontal hand touching chin moving outward
    thanks_r = right_horiz.copy()

    # 14. Please: Flat palm placed on chest vertically tilted
    please_r = right_palm.copy()
    please_r[:, 0] -= 0.12
    please_r[:, 1] += 0.06

    # 15. Washroom: T-shape (thumb between index and middle)
    wash_r = right_t.copy()

    return {
        "Namaste": (namaste_l, namaste_r),
        "Help": (help_l, help_r),
        "Doctor": (doc_l, doc_r),
        "Medicine": (empty_hand, med_r),
        "Water": (empty_hand, water_r),
        "Food": (empty_hand, food_r),
        "Stop": (empty_hand, stop_r),
        "Yes": (empty_hand, yes_r),
        "No": (empty_hand, no_r),
        "Pain": (pain_l, pain_r),
        "Emergency": (emerg_l, emerg_r),
        "Danger": (empty_hand, danger_r),
        "Thank You": (empty_hand, thanks_r),
        "Please": (empty_hand, please_r),
        "Washroom": (empty_hand, wash_r),
    }


def main():
    parser = argparse.ArgumentParser(description="Create distinct rich ISL bootstrap dataset with augmentation.")
    parser.add_argument("--samples-per-class", type=int, default=100, help="Number of samples to generate per class")
    parser.add_argument("--output", type=str, default="data/raw/dataset.csv", help="Output dataset CSV path")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SignBridge: Generating Distinct ISL Benchmark Dataset")
    print("=" * 60)

    gestures = get_canonical_gestures()
    augmenter = LandmarkAugmenter(max_rotation_degrees=8.0, scale_jitter_range=0.08, noise_std=0.005)

    all_rows = []
    print(f"Generating {len(gestures)} distinct classes with {args.samples_per_class} augmented samples each...")

    for sign_name, (left_hand, right_hand) in gestures.items():
        base_vec = np.concatenate([left_hand.flatten(), right_hand.flatten()]).astype(np.float32)
        norm_base = LandmarkPreprocessor.normalize_vector(base_vec)

        # Generate augmented variations
        variations = augmenter.augment_vector(norm_base, num_samples=args.samples_per_class - 1)
        for var_vec in variations:
            clean_vec = LandmarkPreprocessor.normalize_vector(var_vec)
            all_rows.append((clean_vec, sign_name))

    col_names = [f"feat_{i}" for i in range(126)]
    vectors = [r[0] for r in all_rows]
    labels = [r[1] for r in all_rows]

    df = pd.DataFrame(vectors, columns=col_names)
    df["label"] = labels
    df["timestamp"] = int(time.time())

    df.to_csv(output_path, index=False)
    print("\n" + "=" * 60)
    print(f"Success! Generated rich dataset with {len(df)} total samples.")
    print(f"Dataset saved to: {output_path}")
    print(f"Classes ({len(gestures)}): {', '.join(gestures.keys())}")
    print("=" * 60)


if __name__ == "__main__":
    main()
