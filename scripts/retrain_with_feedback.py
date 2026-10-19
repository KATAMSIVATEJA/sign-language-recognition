"""
Continuous Adaptation & Active Retraining Utility for SignBridge.
Merges baseline training data with logged user corrections to fine-tune the model.

Usage:
    python scripts/retrain_with_feedback.py
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

from src.correction.feedback import FeedbackLogger
from src.features.augmenter import LandmarkAugmenter


def main():
    print("=" * 60)
    print("SignBridge: Active Feedback Retraining Pipeline")
    print("=" * 60)

    dataset_path = Path("data/raw/dataset.csv")
    if not dataset_path.exists():
        print("Error: Baseline dataset 'data/raw/dataset.csv' not found.")
        return

    logger = FeedbackLogger("data/corrections/corrections.jsonl")
    corrections = logger.load_corrections()
    print(f"Loaded {len(corrections)} user correction events.")

    if not corrections:
        print("No correction events found in 'data/corrections/corrections.jsonl'.")
        print("Use the SignBridge app and click corrections when gestures are uncertain to accumulate feedback!")
        return

    # Load baseline dataset
    df_base = pd.read_csv(dataset_path)
    feat_cols = [f"feat_{i}" for i in range(126)]

    # Convert corrections into augmented training rows
    augmenter = LandmarkAugmenter()
    correction_rows = []

    print(f"Applying data augmentation (5x) to {len(corrections)} correction samples...")
    for event in corrections:
        vec = np.array(event.vector, dtype=np.float32)
        variations = augmenter.augment_vector(vec, num_samples=5)
        for v in variations:
            correction_rows.append((v, event.corrected_label))

    df_corr = pd.DataFrame([r[0] for r in correction_rows], columns=feat_cols)
    df_corr["label"] = [r[1] for r in correction_rows]
    df_corr["timestamp"] = int(time.time())

    # Combine datasets
    df_combined = pd.concat([df_base, df_corr], ignore_index=True)
    print(f"Combined dataset: {len(df_base)} baseline + {len(df_corr)} feedback = {len(df_combined)} total samples.")

    X = df_combined[feat_cols].values.astype(np.float32)
    y_raw = df_combined["label"].values

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("Retraining Random Forest Classifier with updated feedback...")
    clf = RandomForestClassifier(n_estimators=100, max_depth=16, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    test_acc = clf.score(X_test, y_test)
    print(f"🏆 Retrained Model Test Accuracy: {test_acc * 100:.2f}%")

    # Save updated weights
    joblib.dump(clf, "models/sign_classifier.joblib")
    joblib.dump(label_encoder, "models/label_encoder.joblib")
    print("Updated 'models/sign_classifier.joblib' and 'models/label_encoder.joblib' successfully!")


if __name__ == "__main__":
    main()
