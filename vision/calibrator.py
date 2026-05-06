"""
vision/calibrator.py
--------------------
One-time interactive utility to record the game window bounding box.
Run with:  python main.py --calibrate

The user clicks two corners of the game canvas; the coordinates are
saved to calibration.json. All other modules read this file at startup.
"""

import json
import time
from pathlib import Path

import cv2
import mss
import numpy as np

CALIBRATION_FILE = Path(__file__).parent.parent / "calibration.json"
WINDOW_NAME = "Calibrator — click TOP-LEFT then BOTTOM-RIGHT of game area"

# State for mouse callback
_clicks: list[tuple[int, int]] = []
_full_frame: np.ndarray | None = None


def _on_mouse(event, x: int, y: int, flags, param):
    global _clicks
    if event == cv2.EVENT_LBUTTONDOWN:
        _clicks.append((x, y))
        print(f"[Calibrator] Click recorded: ({x}, {y})  [{len(_clicks)}/2]")


def run_calibration(page=None) -> dict:
    """
    Interactive calibration flow.
    If `page` is supplied (Playwright Page), use it for a screenshot first.
    Returns the calibration dict and writes calibration.json.
    """
    global _full_frame, _clicks
    _clicks = []

    print("\n" + "=" * 60)
    print("  CALIBRATOR")
    print("=" * 60)
    print("A screenshot of your full screen will open in an OpenCV window.")
    print("Click the TOP-LEFT corner of the GAME AREA, then the")
    print("BOTTOM-RIGHT corner.  Press Q to cancel at any time.\n")

    # Capture full screen with mss
    with mss.mss() as sct:
        monitor = sct.monitors[1]   # primary monitor
        raw = sct.grab(monitor)
        _full_frame = cv2.cvtColor(np.array(raw), cv2.COLOR_BGRA2BGR)

    # If page provided, overlay Playwright screenshot for accuracy
    if page is not None:
        try:
            raw_bytes = page.screenshot()
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            pw_frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            # Place playwright screenshot in top-left as reference
            h, w = pw_frame.shape[:2]
            _full_frame[:h, :w] = pw_frame
        except Exception:
            pass

    display = _full_frame.copy()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, _on_mouse)

    while True:
        img = display.copy()

        # Draw click markers
        for i, (cx, cy) in enumerate(_clicks):
            color = (0, 255, 0) if i == 0 else (0, 0, 255)
            cv2.circle(img, (cx, cy), 8, color, -1)
            cv2.putText(img, f"P{i+1}", (cx + 10, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Draw selection rectangle
        if len(_clicks) == 2:
            pt1, pt2 = _clicks[0], _clicks[1]
            cv2.rectangle(img, pt1, pt2, (255, 255, 0), 2)

        instructions = [
            "Click TOP-LEFT of game area (green dot)",
            "Click BOTTOM-RIGHT of game area (red dot)",
            "Press ENTER to confirm | Q to quit",
        ]
        for i, txt in enumerate(instructions):
            cv2.putText(img, txt, (10, 30 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow(WINDOW_NAME, img)
        key = cv2.waitKey(30) & 0xFF

        if key == ord("q"):
            print("[Calibrator] Cancelled.")
            cv2.destroyAllWindows()
            return {}

        if key == 13 and len(_clicks) == 2:   # Enter key
            break

        if len(_clicks) >= 2 and key == 255:
            pass   # wait for Enter

    cv2.destroyAllWindows()

    x1, y1 = _clicks[0]
    x2, y2 = _clicks[1]

    # Normalise so top-left is always first
    left   = min(x1, x2)
    top    = min(y1, y2)
    right  = max(x1, x2)
    bottom = max(y1, y2)

    cal = {
        "game_left":   left,
        "game_top":    top,
        "game_width":  right - left,
        "game_height": bottom - top,
    }

    with open(CALIBRATION_FILE, "w") as f:
        json.dump(cal, f, indent=2)

    print(f"\n[Calibrator] Calibration saved to {CALIBRATION_FILE}")
    print(f"  Left={left}, Top={top}, Width={right-left}, Height={bottom-top}")
    print("You can now run:  python main.py --train\n")

    return cal


def auto_calibrate_from_playwright(page) -> dict:
    """
    Automatically detect the game canvas bounds using Playwright's
    element bounding box — no user interaction required.
    Falls back to interactive calibration if canvas not found.
    """
    print("[Calibrator] Attempting automatic calibration via Playwright...")
    try:
        canvas = page.query_selector("canvas")
        if canvas:
            box = canvas.bounding_box()
            if box:
                # Convert from page-relative to screen-absolute via scroll position
                # These are viewport-relative coords from Playwright
                cal = {
                    "game_left":   int(box["x"]),
                    "game_top":    int(box["y"]),
                    "game_width":  int(box["width"]),
                    "game_height": int(box["height"]),
                }
                print(f"[Calibrator] Canvas found: {cal}")

                # Verify reasonable dimensions
                if cal["game_width"] > 50 and cal["game_height"] > 50:
                    # Account for screen DPI scaling if needed
                    # For most setups viewport coords == screen coords at 100% zoom
                    with open(CALIBRATION_FILE, "w") as f:
                        json.dump(cal, f, indent=2)
                    print(f"[Calibrator] Auto-calibration saved to {CALIBRATION_FILE}")
                    return cal
    except Exception as e:
        print(f"[Calibrator] Auto-calibration failed: {e}")

    print("[Calibrator] Falling back to interactive calibration.")
    return run_calibration(page)
