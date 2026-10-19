"""
Phrasebook manager module for SignBridge.
Handles mapping from recognized ISL signs to natural sentences.
"""

import json
from pathlib import Path
from typing import Dict, Optional


class PhrasebookManager:
    """Manages conversational phrases associated with ISL signs."""

    def __init__(self, phrasebook_path: str = "data/phrases.json"):
        self.path = Path(phrasebook_path)
        self.phrases: Dict[str, str] = {}
        self.load()

    def load(self) -> Dict[str, str]:
        """Loads phrases from the JSON file."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            self.phrases = {}
            return self.phrases

        try:
            with open(self.path, "r", encoding="utf-8") as f:
                self.phrases = json.load(f)
        except json.JSONDecodeError:
            self.phrases = {}
        return self.phrases

    def save(self) -> None:
        """Persists phrases back to the JSON file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.phrases, f, indent=2, ensure_ascii=False)

    def get_phrase(self, sign: str, default: Optional[str] = None) -> str:
        """
        Retrieves the conversational phrase for a sign.
        If no custom phrase exists, returns the provided default or the sign itself.
        """
        if default is None:
            default = sign
        return self.phrases.get(sign, default)

    def set_phrase(self, sign: str, phrase: str) -> None:
        """Adds or updates a phrase mapping."""
        self.phrases[sign] = phrase.strip()
        self.save()

    def delete_phrase(self, sign: str) -> bool:
        """Deletes a phrase mapping if it exists."""
        if sign in self.phrases:
            del self.phrases[sign]
            self.save()
            return True
        return False

    def list_all(self) -> Dict[str, str]:
        """Returns all configured sign-to-phrase mappings."""
        return self.phrases.copy()
