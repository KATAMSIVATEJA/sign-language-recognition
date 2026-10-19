"""
Main entrypoint for SignBridge.
Launches the Indian Sign Language Communication Assistant application.

Usage:
    python run.py
"""

import sys
from pathlib import Path

# Ensure root directory is on PYTHONPATH
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ui.app import main

if __name__ == "__main__":
    print("=" * 60)
    print("Starting SignBridge: Indian Sign Language Communication Assistant")
    print("=" * 60)
    main()
