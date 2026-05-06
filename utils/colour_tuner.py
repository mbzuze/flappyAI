"""
utils/colour_tuner.py
---------------------
Interactive HSV colour range tuner.
Opens a live view of the game with sliders to adjust HSV thresholds
for plane and pipe detection. Saves results to colour_config.json.

Run with:  python main.py --tune-colours
"""

import json
from pathlib import Path
import cv2
import numpy as np

COLOUR_CONFIG_FILE = Path(__file__).parent.parent / "colour_config.json"

WINDOW_MAIN    = "Colour Tuner — Frame"
WINDOW_MASK_P  = "Colour Tuner — Plane Mask"
WINDOW_MASK_P2 = "Colour Tuner — Pipe Mask"
WINDOW_CTRL    = "Colour Tuner — Controls"

DEFAULTS = {
    "plane": {
        "h_lo": 0, "h_hi": 180,
        "s_lo": 0, "s_hi": 255,
        "v_lo": 0, "v_hi": 80,
    },
    "pipe": {
        "h_lo": 0,   "h_hi": 180,
        "s_lo": 0,   "s_hi": 50,
        "v_lo": 200, "v_hi": 255,
    },
}


def _nothing(x):
    pass


def run_colour_tuner(capture) -> dict:
    """
    Interactive HSV tuner. Returns updated colour config.
    """
    cv2.namedWindow(WINDOW_CTRL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_CTRL, 400, 500)

    # Create trackbars for PLANE
    for label, key, min_val, max_val, default in [
        ("Plane H-Lo",  "plane_hlo", 0, 180, DEFAULTS["plane"]["h_lo"]),
        ("Plane H-Hi",  "plane_hhi", 0, 180, DEFAULTS["plane"]["h_hi"]),
        ("Plane S-Lo",  "plane_slo", 0, 255, DEFAULTS["plane"]["s_lo"]),
        ("Plane S-Hi",  "plane_shi", 0, 255, DEFAULTS["plane"]["s_hi"]),
        ("Plane V-Lo",  "plane_vlo", 0, 255, DEFAULTS["plane"]["v_lo"]),
        ("Plane V-Hi",  "plane_vhi", 0, 255, DEFAULTS["plane"]["v_hi"]),
        ("Pipe H-Lo",   "pipe_hlo",  0, 180, DEFAULTS["pipe"]["h_lo"]),
        ("Pipe H-Hi",   "pipe_hhi",  0, 180, DEFAULTS["pipe"]["h_hi"]),
        ("Pipe S-Lo",   "pipe_slo",  0, 255, DEFAULTS["pipe"]["s_lo"]),
        ("Pipe S-Hi",   "pipe_shi",  0, 255, DEFAULTS["pipe"]["s_hi"]),
        ("Pipe V-Lo",   "pipe_vlo",  0, 255, DEFAULTS["pipe"]["v_lo"]),
        ("Pipe V-Hi",   "pipe_vhi",  0, 255, DEFAULTS["pipe"]["v_hi"]),
    ]:
        cv2.createTrackbar(label, WINDOW_CTRL, default, max_val, _nothing)

    cv2.namedWindow(WINDOW_MAIN,    cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_MASK_P,  cv2.WINDOW_NORMAL)
    cv2.namedWindow(WINDOW_MASK_P2, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_MAIN,    480, 720)
    cv2.resizeWindow(WINDOW_MASK_P,  480, 720)
    cv2.resizeWindow(WINDOW_MASK_P2, 480, 720)

    print("\n[ColourTuner] Adjust sliders to isolate plane/pipe colours.")
    print("  Press S to save config and exit.")
    print("  Press Q to quit without saving.\n")

    while True:
        frame = capture.grab()
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Read trackbars
        ph_lo = cv2.getTrackbarPos("Plane H-Lo", WINDOW_CTRL)
        ph_hi = cv2.getTrackbarPos("Plane H-Hi", WINDOW_CTRL)
        ps_lo = cv2.getTrackbarPos("Plane S-Lo", WINDOW_CTRL)
        ps_hi = cv2.getTrackbarPos("Plane S-Hi", WINDOW_CTRL)
        pv_lo = cv2.getTrackbarPos("Plane V-Lo", WINDOW_CTRL)
        pv_hi = cv2.getTrackbarPos("Plane V-Hi", WINDOW_CTRL)

        pp_hlo = cv2.getTrackbarPos("Pipe H-Lo", WINDOW_CTRL)
        pp_hhi = cv2.getTrackbarPos("Pipe H-Hi", WINDOW_CTRL)
        pp_slo = cv2.getTrackbarPos("Pipe S-Lo", WINDOW_CTRL)
        pp_shi = cv2.getTrackbarPos("Pipe S-Hi", WINDOW_CTRL)
        pp_vlo = cv2.getTrackbarPos("Pipe V-Lo", WINDOW_CTRL)
        pp_vhi = cv2.getTrackbarPos("Pipe V-Hi", WINDOW_CTRL)

        plane_mask = cv2.inRange(
            hsv,
            np.array([ph_lo, ps_lo, pv_lo]),
            np.array([ph_hi, ps_hi, pv_hi]),
        )
        pipe_mask = cv2.inRange(
            hsv,
            np.array([pp_hlo, pp_slo, pp_vlo]),
            np.array([pp_hhi, pp_shi, pp_vhi]),
        )

        cv2.imshow(WINDOW_MAIN,    frame)
        cv2.imshow(WINDOW_MASK_P,  plane_mask)
        cv2.imshow(WINDOW_MASK_P2, pipe_mask)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("s"):
            config = {
                "plane": {
                    "h_lo": ph_lo, "h_hi": ph_hi,
                    "s_lo": ps_lo, "s_hi": ps_hi,
                    "v_lo": pv_lo, "v_hi": pv_hi,
                },
                "pipe": {
                    "h_lo": pp_hlo, "h_hi": pp_hhi,
                    "s_lo": pp_slo, "s_hi": pp_shi,
                    "v_lo": pp_vlo, "v_hi": pp_vhi,
                },
            }
            with open(COLOUR_CONFIG_FILE, "w") as f:
                json.dump(config, f, indent=2)
            print(f"[ColourTuner] Config saved to {COLOUR_CONFIG_FILE}")
            break
        elif key == ord("q"):
            print("[ColourTuner] Exiting without saving.")
            break

    cv2.destroyAllWindows()
    return {}
