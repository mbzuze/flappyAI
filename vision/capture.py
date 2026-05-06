"""
vision/capture.py
-----------------
Captures the current game frame as a BGR numpy array.
Supports two backends: mss (fast) and Playwright screenshots (fallback).
"""

import json
import os
import time
import numpy as np
import cv2
from pathlib import Path

CALIBRATION_FILE = Path(__file__).parent.parent / "calibration.json"


# ------------------------------------------------------------------
# MSS-based capture (preferred — ~15ms latency)
# ------------------------------------------------------------------

class MSSCapture:
    """Screen capture using the mss library."""

    def __init__(self, calibration: dict):
        import mss
        self._sct = mss.mss()
        self._monitor = {
            "top":    calibration["game_top"],
            "left":   calibration["game_left"],
            "width":  calibration["game_width"],
            "height": calibration["game_height"],
        }
        print(f"[Capture/MSS] Monitor region: {self._monitor}")

    def grab(self) -> np.ndarray:
        """Return a BGR numpy array of the game region."""
        raw = self._sct.grab(self._monitor)
        frame = np.array(raw)                       # BGRA
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def close(self):
        self._sct.close()


# ------------------------------------------------------------------
# Playwright-based capture (fallback — ~80ms latency)
# ------------------------------------------------------------------

class PlaywrightCapture:
    """Screen capture using Playwright page.screenshot()."""

    def __init__(self, page):
        self._page = page
        print("[Capture/Playwright] Using Playwright screenshot backend.")

    def grab(self) -> np.ndarray:
        """Return a BGR numpy array of the full page."""
        raw = self._page.screenshot()
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame

    def close(self):
        pass


# ------------------------------------------------------------------
# Factory
# ------------------------------------------------------------------

def load_calibration() -> dict | None:
    """Load calibration.json if it exists; return None otherwise."""
    if CALIBRATION_FILE.exists():
        with open(CALIBRATION_FILE, "r") as f:
            cal = json.load(f)
        print(f"[Capture] Loaded calibration: {cal}")
        return cal
    return None


def create_capture(page=None) -> "MSSCapture | PlaywrightCapture":
    """
    Create the best available capture backend.
    Prefers MSS if calibration.json exists, otherwise falls back to Playwright.
    """
    cal = load_calibration()
    if cal:
        try:
            return MSSCapture(cal)
        except ImportError:
            print("[Capture] mss not available, falling back to Playwright.")

    if page is None:
        raise ValueError(
            "No calibration.json found and no Playwright page provided. "
            "Run 'python main.py --calibrate' first."
        )
    return PlaywrightCapture(page)
