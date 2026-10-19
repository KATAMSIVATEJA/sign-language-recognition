"""
Model training pipeline for SignBridge.
Trains a confidence-aware Random Forest classifier on normalized ISL landmark data.

Usage:
    python train.py --data data/raw/dataset.csv
"""

import argparse
import json
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def main():
    parser = argparse.ArgumentParser(description="Train SignBridge gesture classifier.")
    parser.add_argument("--data", type=str, default="data/raw/dataset.csv", help="Path to input dataset CSV")
    parser.add_argument("--output-model", type=str, default="models/sign_classifier.joblib", help="Output model path")
    parser.add_argument("--output-encoder", type=str, default="models/label_encoder.joblib", help="Output encoder path")
    parser.add_argument("--test-size", type=float, default=0.20, help="Fraction of data for testing")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Error: Dataset file '{data_path}' not found.")
        print("Run 'python scripts/create_bootstrap_dataset.py' or 'scripts/record_samples.py' first.")
        return

    print("=" * 60)
    print("SignBridge: Training Indian Sign Language Classifier")
    print("=" * 60)

    # Load dataset
    print(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Total samples loaded: {len(df)}")

    feat_cols = [f"feat_{i}" for i in range(126)]
    missing_cols = [c for c in feat_cols if c not in df.columns]
    if missing_cols:
        print(f"Error: Dataset is missing {len(missing_cols)} landmark feature columns.")
        return

    X = df[feat_cols].values.astype(np.float32)
    raw_labels = df["label"].values

    # Encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(raw_labels)
    classes = label_encoder.classes_
    print(f"Number of classes: {len(classes)}")
    print(f"Classes: {', '.join(classes)}")

    # Stratified Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    print(f"\nTrain set size: {len(X_train)} samples")
    print(f"Test set size:  {len(X_test)} samples")

    # Train Random Forest Classifier
    print("\nTraining Random Forest Classifier (100 estimators)...")
    start_time = time.time()
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=16,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)
    train_duration = time.time() - start_time
    print(f"Training completed in {train_duration:.2f} seconds.")

    # Evaluate model
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)

    print("\n" + "=" * 60)
    print(f"🏆 OVERALL TEST ACCURACY: {test_acc * 100:.2f}%")
    print("=" * 60)

    print("\nDetailed Classification Report:")
    report_dict = classification_report(
        y_test, y_pred, target_names=classes, output_dict=True
    )
    print(classification_report(y_test, y_pred, target_names=classes))

    # Save artifacts
    model_path = Path(args.output_model)
    encoder_path = Path(args.output_encoder)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(clf, model_path)
    joblib.dump(label_encoder, encoder_path)
    print(f"\nSaved model weights to:  {model_path}")
    print(f"Saved label encoder to:  {encoder_path}")

    # Save metrics JSON for project documentation
    metrics_path = model_path.parent / "metrics.json"
    metrics_data = {
        "overall_accuracy": float(test_acc),
        "num_classes": len(classes),
        "classes": list(classes),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "classification_report": report_dict,
        "confusion_matrix": conf_matrix.tolist(),
        "trained_timestamp": int(time.time()),
    }
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_data, f, indent=2)
    print(f"Saved evaluation metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
