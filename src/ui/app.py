"""
Modern Desktop GUI Dashboard for SignBridge.
Built with CustomTkinter for real-time video, confidence display,
user-guided correction, and personalized phrasebook customization.
"""

from pathlib import Path
import subprocess
import sys
import threading
import time
import cv2
import customtkinter as ctk
from PIL import Image, ImageTk
import numpy as np
import yaml

from src.capture.camera import VideoCamera
from src.features.landmark_extractor import LandmarkExtractor
from src.features.preprocessor import LandmarkPreprocessor
from src.recognition.classifier import SignClassifier, PredictionResult
from src.recognition.smoothing import TemporalSmoother
from src.phrasebook.manager import PhrasebookManager
from src.correction.feedback import FeedbackLogger


class SignBridgeApp(ctk.CTk):
    """Main SignBridge Application Window."""

    def __init__(self):
        super().__init__()

        # Window configuration
        self.title("SignBridge - Indian Sign Language Communication Assistant")
        self.geometry("1180x760")
        self.minsize(1050, 680)

        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        # Initialize core backend modules
        self.config_path = Path("config/config.yaml")
        self.camera = VideoCamera(camera_index=0, width=640, height=480, fps=30)
        self.extractor = LandmarkExtractor(model_path="models/hand_landmarker.task", mirror_input=True)
        self.classifier = SignClassifier()
        self.smoother = TemporalSmoother(window_size=7, debounce_frames=4)
        self.phrasebook = PhrasebookManager("data/phrases.json")
        self.feedback_logger = FeedbackLogger("data/corrections/corrections.jsonl")

        self.active_prediction = PredictionResult(
            label="Waiting for gesture...",
            confidence=0.0,
            status="UNKNOWN",
            top_candidates=[],
            raw_probabilities=np.array([]),
        )
        self.last_norm_vector = np.zeros(126, dtype=np.float32)
        self.vocabulary_list = self._load_vocabulary()

        self._build_ui()
        self._bind_shortcuts()

        # Start camera & frame update loop
        self.is_running = True
        self.camera.start()
        self.after(20, self._process_frame)

    def _load_vocabulary(self) -> list:
        """Loads vocabulary list for dropdown selector."""
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
                vocab = []
                for _, signs in cfg.get("vocabulary", {}).items():
                    if isinstance(signs, list):
                        vocab.extend(signs)
                return sorted(list(set(vocab)))
        return ["Namaste", "Water", "Food", "Help", "Doctor", "Pain", "Yes", "No", "Stop", "Emergency"]

    def _build_ui(self):
        """Constructs modern two-column UI layout."""
        self.grid_columnconfigure(0, weight=3)  # Video column
        self.grid_columnconfigure(1, weight=2)  # Controls column
        self.grid_rowconfigure(0, weight=1)

        # ----------------- LEFT PANEL (Video & Live HUD) -----------------
        left_frame = ctk.CTkFrame(self, corner_radius=12)
        left_frame.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")
        left_frame.grid_columnconfigure(0, weight=1)

        # App Header
        header_frame = ctk.CTkFrame(left_frame, fg_color="transparent")
        header_frame.pack(fill="x", padx=15, pady=(10, 5))
        ctk.CTkLabel(
            header_frame,
            text="🤟 SignBridge Live Assistant",
            font=ctk.CTkFont(size=22, weight="bold")
        ).pack(side="left")
        self.fps_badge = ctk.CTkLabel(
            header_frame,
            text="FPS: --",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#00E676"
        )
        self.fps_badge.pack(side="right")

        # Camera Stream Viewport
        self.video_label = ctk.CTkLabel(
            left_frame,
            text="Initializing camera feed...",
            corner_radius=8,
            fg_color="#1E1E1E"
        )
        self.video_label.pack(padx=15, pady=5, fill="both", expand=True)

        # Recognition HUD Card
        hud_card = ctk.CTkFrame(left_frame, corner_radius=10, fg_color="#2A2A2A")
        hud_card.pack(fill="x", padx=15, pady=10)

        # Live Recognized Sign & Confidence Badge
        rec_top = ctk.CTkFrame(hud_card, fg_color="transparent")
        rec_top.pack(fill="x", padx=15, pady=(8, 2))

        self.sign_label = ctk.CTkLabel(
            rec_top,
            text="Show hands to camera",
            font=ctk.CTkFont(size=24, weight="bold"),
            text_color="#FFFFFF"
        )
        self.sign_label.pack(side="left")

        self.status_badge = ctk.CTkLabel(
            rec_top,
            text="[UNKNOWN]",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#9E9E9E"
        )
        self.status_badge.pack(side="right")

        # Confidence Progress Bar
        self.conf_bar = ctk.CTkProgressBar(hud_card, height=10, corner_radius=5)
        self.conf_bar.pack(fill="x", padx=15, pady=6)
        self.conf_bar.set(0.0)

        # Conversational Sentence Expansion
        phrase_row = ctk.CTkFrame(hud_card, fg_color="transparent")
        phrase_row.pack(fill="x", padx=15, pady=(4, 10))

        self.sentence_display = ctk.CTkLabel(
            phrase_row,
            text="Conversational sentence will appear here...",
            font=ctk.CTkFont(size=15, slant="italic"),
            text_color="#81D4FA",
            wraplength=480,
            justify="left"
        )
        self.sentence_display.pack(side="left", fill="x", expand=True)

        self.speak_btn = ctk.CTkButton(
            phrase_row,
            text="🔊 Speak",
            width=85,
            height=32,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._speak_current_sentence
        )
        self.speak_btn.pack(side="right", padx=(10, 0))

        # ----------------- RIGHT PANEL (Correction & Phrasebook) -----------------
        right_frame = ctk.CTkFrame(self, corner_radius=12)
        right_frame.grid(row=0, column=1, padx=(0, 15), pady=15, sticky="nsew")

        # Section 1: User-Guided Correction Panel
        ctk.CTkLabel(
            right_frame,
            text="🎯 User-Guided Correction",
            font=ctk.CTkFont(size=17, weight="bold")
        ).pack(anchor="w", padx=15, pady=(15, 2))

        ctk.CTkLabel(
            right_frame,
            text="Model uncertain? Click a suggestion or press (1, 2, 3):",
            font=ctk.CTkFont(size=12),
            text_color="#B0BEC5"
        ).pack(anchor="w", padx=15, pady=(0, 8))

        self.cand_btn_frame = ctk.CTkFrame(right_frame, fg_color="transparent")
        self.cand_btn_frame.pack(fill="x", padx=15, pady=4)

        self.cand_buttons = []
        for i in range(3):
            btn = ctk.CTkButton(
                self.cand_btn_frame,
                text=f"{i+1}. --",
                height=34,
                font=ctk.CTkFont(size=13, weight="bold"),
                command=lambda idx=i: self._apply_candidate_correction(idx)
            )
            btn.pack(fill="x", pady=3)
            self.cand_buttons.append(btn)

        # Custom Manual Correction Dropdown
        manual_row = ctk.CTkFrame(right_frame, fg_color="transparent")
        manual_row.pack(fill="x", padx=15, pady=(6, 12))

        self.manual_dropdown = ctk.CTkComboBox(
            manual_row,
            values=self.vocabulary_list,
            height=32,
            width=180
        )
        self.manual_dropdown.pack(side="left", fill="x", expand=True)

        self.override_btn = ctk.CTkButton(
            manual_row,
            text="Override",
            width=90,
            height=32,
            fg_color="#D32F2F",
            hover_color="#B71C1C",
            command=self._apply_manual_dropdown_correction
        )
        self.override_btn.pack(side="right", padx=(8, 0))

        self.feedback_status = ctk.CTkLabel(
            right_frame,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="#00E676"
        )
        self.feedback_status.pack(anchor="w", padx=15, pady=2)

        # Separator line
        ctk.CTkFrame(right_frame, height=2, fg_color="#37474F").pack(fill="x", padx=15, pady=10)

        # Section 2: Personalized Phrasebook Manager
        ctk.CTkLabel(
            right_frame,
            text="📖 Personalized Phrasebook",
            font=ctk.CTkFont(size=17, weight="bold")
        ).pack(anchor="w", padx=15, pady=(4, 2))

        ctk.CTkLabel(
            right_frame,
            text="Customize the spoken sentence for any sign:",
            font=ctk.CTkFont(size=12),
            text_color="#B0BEC5"
        ).pack(anchor="w", padx=15, pady=(0, 8))

        self.phrase_sign_dropdown = ctk.CTkComboBox(
            right_frame,
            values=self.vocabulary_list,
            height=32,
            command=self._on_phrase_sign_selected
        )
        self.phrase_sign_dropdown.pack(fill="x", padx=15, pady=4)

        self.phrase_entry = ctk.CTkEntry(
            right_frame,
            height=36,
            placeholder_text="Enter custom conversational phrase..."
        )
        self.phrase_entry.pack(fill="x", padx=15, pady=6)

        self.save_phrase_btn = ctk.CTkButton(
            right_frame,
            text="💾 Save to Phrasebook",
            height=32,
            command=self._save_custom_phrase
        )
        self.save_phrase_btn.pack(fill="x", padx=15, pady=4)

        # Section 3: Footer & Capstone Stats
        stats_frame = ctk.CTkFrame(right_frame, corner_radius=8, fg_color="#212121")
        stats_frame.pack(side="bottom", fill="x", padx=15, pady=15)

        self.stats_label = ctk.CTkLabel(
            stats_frame,
            text="Model: RF (93.0% Acc) | Corrections Logged: 0",
            font=ctk.CTkFont(size=11),
            text_color="#90A4AE"
        )
        self.stats_label.pack(padx=10, pady=8)

        # Set initial phrasebook selection
        if self.vocabulary_list:
            self.phrase_sign_dropdown.set(self.vocabulary_list[0])
            self._on_phrase_sign_selected(self.vocabulary_list[0])

    def _bind_shortcuts(self):
        """Binds hotkeys 1, 2, 3 for rapid user correction without touching mouse."""
        self.bind("<Key-1>", lambda e: self._apply_candidate_correction(0))
        self.bind("<Key-2>", lambda e: self._apply_candidate_correction(1))
        self.bind("<Key-3>", lambda e: self._apply_candidate_correction(2))

    def _on_phrase_sign_selected(self, chosen_sign: str):
        """Loads selected sign's current phrase into entry box."""
        current_phrase = self.phrasebook.get_phrase(chosen_sign)
        self.phrase_entry.delete(0, "end")
        self.phrase_entry.insert(0, current_phrase)

    def _save_custom_phrase(self):
        """Saves edited phrase back to phrases.json."""
        sign = self.phrase_sign_dropdown.get()
        new_phrase = self.phrase_entry.get().strip()
        if sign and new_phrase:
            self.phrasebook.set_phrase(sign, new_phrase)
            self.feedback_status.configure(
                text=f"✓ Updated phrasebook for '{sign}'",
                text_color="#00E676"
            )
            # Update current display if active
            if self.active_prediction.label == sign:
                self.sentence_display.configure(text=f'"{new_phrase}"')

    def _apply_candidate_correction(self, index: int):
        """Applies correction from top-3 candidate suggestions."""
        if not self.active_prediction.top_candidates or index >= len(self.active_prediction.top_candidates):
            return

        chosen_sign, _ = self.active_prediction.top_candidates[index]
        self._record_correction(chosen_sign)

    def _apply_manual_dropdown_correction(self):
        """Applies manual correction chosen from dropdown."""
        chosen_sign = self.manual_dropdown.get()
        if chosen_sign:
            self._record_correction(chosen_sign)

    def _record_correction(self, corrected_sign: str):
        """Logs user correction and immediately overrides active state."""
        prev_sign = self.active_prediction.label
        self.feedback_logger.log_correction(
            vector_126=self.last_norm_vector,
            predicted_label=prev_sign,
            corrected_label=corrected_sign,
            confidence=self.active_prediction.confidence,
        )

        # Override active UI state
        self.active_prediction.label = corrected_sign
        self.active_prediction.status = "CONFIDENT"
        self.active_prediction.confidence = 1.0

        # Update displays
        self.sign_label.configure(text=corrected_sign, text_color="#00E676")
        self.status_badge.configure(text="[CORRECTED]", text_color="#00E676")
        self.conf_bar.set(1.0)
        self.conf_bar.configure(progress_color="#00E676")

        new_phrase = self.phrasebook.get_phrase(corrected_sign)
        self.sentence_display.configure(text=f'"{new_phrase}"')

        count = self.feedback_logger.total_corrections
        self.stats_label.configure(text=f"Model: RF (93.0% Acc) | Corrections Logged: {count}")
        self.feedback_status.configure(
            text=f"✓ Corrected '{prev_sign}' → '{corrected_sign}'",
            text_color="#00E676"
        )

    def _speak_current_sentence(self):
        """Speaks the current conversational sentence using native macOS TTS (100% offline)."""
        text = self.phrasebook.get_phrase(self.active_prediction.label)
        if not text or self.active_prediction.label in ("Waiting for gesture...", "No Hand Detected"):
            return

        def _run_tts():
            if sys.platform == "darwin":
                subprocess.run(["say", text])

        threading.Thread(target=_run_tts, daemon=True).start()

    def _process_frame(self):
        """Main non-blocking camera and recognition loop."""
        if not self.is_running:
            return

        ret, frame = self.camera.read_frame()
        if ret and frame is not None:
            # 1. MediaPipe Dual-Hand Extraction
            result, mirrored = self.extractor.extract(frame)

            # 2. Normalization
            norm_vector = LandmarkPreprocessor.normalize_vector(result.vector)
            self.last_norm_vector = norm_vector

            # 3. Confidence-aware classification & temporal smoothing
            raw_pred = self.classifier.predict(norm_vector, top_k=3)
            pred = self.smoother.update(raw_pred)
            self.active_prediction = pred

            # 4. Update HUD Text & Badges
            self.fps_badge.configure(text=f"FPS: {self.camera.fps:.1f}")

            if pred.status == "CONFIDENT":
                color = "#00E676"  # Bright Green
                badge_text = f"[CONFIDENT {pred.confidence*100:.0f}%]"
            elif pred.status == "UNCERTAIN":
                color = "#FFD600"  # Amber Yellow
                badge_text = f"[UNCERTAIN {pred.confidence*100:.0f}%]"
            else:
                color = "#9E9E9E"  # Gray
                badge_text = "[UNKNOWN]"

            self.sign_label.configure(text=pred.label, text_color=color)
            self.status_badge.configure(text=badge_text, text_color=color)
            self.conf_bar.set(pred.confidence)
            self.conf_bar.configure(progress_color=color)

            # Update sentence display
            sentence = self.phrasebook.get_phrase(pred.label)
            self.sentence_display.configure(text=f'"{sentence}"')

            # Update candidate buttons
            for i, btn in enumerate(self.cand_buttons):
                if i < len(pred.top_candidates):
                    cand_label, cand_prob = pred.top_candidates[i]
                    btn.configure(
                        text=f"{i+1}. {cand_label} ({cand_prob*100:.0f}%)",
                        state="normal"
                    )
                else:
                    btn.configure(text=f"{i+1}. --", state="disabled")

            # 5. Render Video Frame to CTkImage
            annotated = self.extractor.draw_landmarks(mirrored, result)
            rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)

            # Resize keeping aspect ratio
            display_w = 600
            display_h = int(display_w * (480 / 640))
            ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(display_w, display_h))

            self.video_label.configure(image=ctk_img, text="")

        # Schedule next frame in 15ms (~30-60 FPS)
        self.after(15, self._process_frame)

    def destroy(self):
        """Clean shutdown of camera and window."""
        self.is_running = False
        self.camera.release()
        super().destroy()


def main():
    app = SignBridgeApp()
    app.mainloop()


if __name__ == "__main__":
    main()
