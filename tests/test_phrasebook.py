import tempfile
from pathlib import Path
from src.phrasebook.manager import PhrasebookManager


def test_phrasebook_load_and_get():
    """Tests loading the default phrases file and retrieving phrases."""
    manager = PhrasebookManager("data/phrases.json")
    assert "Water" in manager.list_all()
    phrase = manager.get_phrase("Water")
    assert "water" in phrase.lower()


def test_phrasebook_crud_in_temp_file():
    """Tests CRUD operations on a temporary file."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        manager = PhrasebookManager(tmp_path)
        # Test empty initial
        assert manager.list_all() == {}

        # Test set
        manager.set_phrase("Help", "Please assist me right away.")
        assert manager.get_phrase("Help") == "Please assist me right away."

        # Test fallback
        assert manager.get_phrase("UnknownSign") == "UnknownSign"

        # Test delete
        assert manager.delete_phrase("Help") is True
        assert manager.get_phrase("Help") == "Help"
        assert manager.delete_phrase("NonExistent") is False
    finally:
        Path(tmp_path).unlink(missing_ok=True)
