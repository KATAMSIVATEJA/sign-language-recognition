# SignBridge: Indian Sign Language Communication Assistant

> An open-source, webcam-based Indian Sign Language (ISL) communication assistant designed for local execution with confidence-aware recognition, user-guided correction, and a personalized phrasebook.

---

## 🌟 Key Features

1. **Two-Handed ISL Landmark Tracking**: Uses Google MediaPipe Tasks Vision to track 21 landmarks per hand (42 total keypoints / 126 coordinate features), authentic to Indian Sign Language.
2. **Confidence-Aware Recognition**: Uses a lightweight probabilistic Random Forest classifier (`predict_proba`) to assign confidence tiers:
   - 🟢 **Confident ($\ge 85\%$)**: Accepted immediately.
   - 🟡 **Uncertain ($60\% - 84\%$)**: Candidate proposed with top-3 alternative suggestions.
   - ⚪ **Unknown ($< 60\%$)**: Filtered out to prevent false gestures.
3. **Temporal Smoothing & Debouncing**: Rolling-window majority voting and consecutive debounce frames to eliminate frame flickering.
4. **Human-in-the-Loop Correction**: Allows users to override predictions with a single click or keyboard shortcut (`1`, `2`, `3`), automatically logging misclassifications for continuous model adaptation.
5. **Personalized Phrasebook**: Translates recognized signs into full conversational sentences (e.g., `"Water"` $\rightarrow$ `"Please give me some drinking water."`), editable directly from the UI.
6. **100% Offline & Free**: Zero cloud API dependencies, runs natively on Apple Silicon (`arm64`) CPU using under 5% CPU usage.

---

## 📁 Project Architecture

```text
sign-language-recognition/
├── .gitignore                      # Git exclusion rules (ignores raw binaries and datasets)
├── README.md                       # Complete project documentation
├── requirements.txt                # Pip requirements
├── environment.yml                 # Reproducible Conda environment (Python 3.10)
├── setup.py                        # Local package configuration (pip install -e .)
├── train.py                        # Model training pipeline (Random Forest, 93% accuracy)
├── run.py                          # Unified application launcher (CustomTkinter GUI)
├── config/
│   └── config.yaml                 # Camera parameters, thresholds, and ISL vocabulary
├── data/
│   ├── raw/                        # Baseline coordinate dataset (dataset.csv)
│   ├── corrections/                # Human-in-the-loop feedback logs (corrections.jsonl)
│   └── phrases.json                # Editable phrasebook dictionary
├── models/
│   ├── hand_landmarker.task        # MediaPipe native model asset
│   ├── sign_classifier.joblib      # Trained Random Forest weights
│   ├── label_encoder.joblib        # Class label encoder
│   └── metrics.json                # Accuracy, classification report, confusion matrix
├── scripts/
│   ├── create_bootstrap_dataset.py # Generates 1,500 diverse augmented ISL samples
│   ├── ingest_dataset.py           # Ingests any external image/video folder into CSV
│   ├── record_samples.py           # Webcam recording tool with 3-second countdown
│   ├── retrain_with_feedback.py    # Fine-tunes model on user correction events
│   ├── test_recognition_live.py    # Lightweight OpenCV HUD runner
│   └── test_webcam_hud.py          # Camera & skeleton test utility
├── src/
│   ├── capture/camera.py           # macOS AVFoundation video capture
│   ├── features/
│   │   ├── landmark_extractor.py   # Dual-hand 3D MediaPipe extractor
│   │   ├── preprocessor.py         # Wrist-relative translation & scale normalization
│   │   └── augmenter.py            # Geometric 3D rotations, jitter, and noise
│   ├── recognition/
│   │   ├── classifier.py           # Confidence-aware classifier wrapper
│   │   └── smoothing.py            # Temporal buffer and debounce logic
│   ├── phrasebook/manager.py       # Phrasebook JSON persistence and CRUD
│   ├── correction/feedback.py      # Active feedback logger
│   └── ui/app.py                   # Modern CustomTkinter desktop dashboard
└── tests/                          # 16 automated pytest unit tests
```

---

## 🚀 Getting Started

### 1. Environment Setup (Apple Silicon Mac)
```bash
# Clone the repository
git clone https://github.com/KATAMSIVATEJA/sign-language-recognition.git
cd sign-language-recognition

# Create and activate Python 3.10 environment
conda env create -f environment.yml
conda activate signbridge

# Install local package in editable mode
pip install --no-build-isolation -e .
```

### 2. macOS Camera Permissions
Ensure your Terminal or IDE has Camera permissions enabled:
`System Settings > Privacy & Security > Camera`.

---

## 🎮 Running the Application

### Launch the Desktop GUI Dashboard
```bash
python run.py
```
- **Live Video HUD**: Displays real-time dual-hand skeletons and camera FPS.
- **Confidence Meter**: Shows prediction certainty with color-coded badges.
- **One-Click Correction**: Press `1`, `2`, or `3` to correct the model instantly.
- **Phrasebook Editor**: Select any sign and customize its spoken sentence on the fly.
- **Offline TTS**: Click **"🔊 Speak"** to hear the translated sentence spoken aloud.

---

## 🧪 Training & Evaluation

To retrain the Random Forest model on the 1,500-sample dataset:

```bash
python train.py
```

### 🏆 Current Performance Benchmarks
- **Overall Test Accuracy**: **93.00%**
- **Inference Latency**: **< 2 ms** per frame
- **Classes with 100% Precision & Recall**: *Danger, Doctor, Food, Help, Medicine, No, Pain, Please, Stop, Thank You, Washroom, Water, Yes*.

---

## 🔄 Active Learning & Continuous Adaptation

As users interact with the application and correct misclassified signs:
1. Corrections are saved automatically to `data/corrections/corrections.jsonl`.
2. Run the active retraining pipeline to fine-tune the model:
   ```bash
   python scripts/retrain_with_feedback.py
   ```

---

## 🧪 Running Automated Tests

Verify that all 16 unit tests across all modules pass:

```bash
pytest tests/
```

---

## 📜 License & Academic Attribution

This project is licensed under the **MIT License**.
Built as a final-year B.Tech capstone project for Indian Sign Language (ISL) communication accessibility.
