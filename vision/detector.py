"""
vision/detector.py
------------------
OpenCV-based computer vision module that extracts game state variables
from a raw BGR frame: plane position, pipe gaps, death detection, and score.

Game-specific tuning for flappy.flysafair.co.za:
  - Background: light sky blue  (~#87CEEB)
  - Plane:      small black pixel-art aircraft sprite (dark pixels)
  - Pipes/Walls: white fluffy cloud columns (very light, low saturation)
  - Game-over:  white modal with pink "Game Over" text (~#E91E8C)
"""

import json
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple
import time

import cv2
import numpy as np

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------

CALIBRATION_FILE = Path(__file__).parent.parent / "calibration.json"
ASSETS_DIR       = Path(__file__).parent.parent / "assets"

# HSV colour ranges — adjust these with the colour-picker in calibrator.py
# or by running `python main.py --calibrate --hsv`

# Plane: dark pixel-art sprite (appears as dark/black region in sky)
PLANE_LOWER_HSV = np.array([0,   0,   0  ])
PLANE_UPPER_HSV = np.array([180, 255, 80 ])

# Pipes/Clouds: very bright, nearly white, low saturation
PIPE_LOWER_HSV  = np.array([0,   0,   200])
PIPE_UPPER_HSV  = np.array([180, 50,  255])

# Sky background: light blue (used to EXCLUDE from pipe mask in ambiguous zones)
SKY_LOWER_HSV   = np.array([90,  30,  140])
SKY_UPPER_HSV   = np.array([130, 160, 255])

# Game-over screen: check for pink/magenta "Game Over" text
GAMEOVER_LOWER_HSV = np.array([140, 80, 100])
GAMEOVER_UPPER_HSV = np.array([175, 255, 255])

# Minimum contour areas (pixels²) — prevents noise from being detected
PLANE_MIN_AREA = 50
PIPE_MIN_AREA  = 500


# ------------------------------------------------------------------
# GameState dataclass
# ------------------------------------------------------------------

@dataclass
class GameState:
    plane_y: float          # 0.0 (top) → 1.0 (bottom), normalised
    plane_velocity: float   # estimated from delta(plane_y), normalised −1.0 → 1.0
    pipe_x: float           # 0.0 (at plane) → 1.0 (far right), normalised
    gap_center_y: float     # 0.0 (top) → 1.0 (bottom), normalised
    is_dead: bool
    score: int


# ------------------------------------------------------------------
# Detector class
# ------------------------------------------------------------------

class Detector:
    def __init__(self, calibration: Optional[dict] = None):
        """
        calibration: dict from calibration.json, or None to load from file.
        """
        if calibration is None:
            if CALIBRATION_FILE.exists():
                with open(CALIBRATION_FILE) as f:
                    calibration = json.load(f)
            else:
                calibration = {}

        self._cal = calibration
        self._prev_plane_y_px: Optional[float] = None   # for velocity estimation
        self._prev_score: int = 0

        # Template for plane (optional fallback)
        self._plane_template: Optional[np.ndarray] = None
        tmpl_path = ASSETS_DIR / "plane_template.png"
        if tmpl_path.exists():
            self._plane_template = cv2.imread(str(tmpl_path), cv2.IMREAD_GRAYSCALE)

        # Debug mode
        self.debug = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, frame: np.ndarray, prev_state: Optional[GameState] = None) -> GameState:
        """
        Process a BGR frame and return a GameState.
        prev_state is used only for velocity estimation cross-check.
        """
        h, w = frame.shape[:2]

        # --- 1. Game-over detection (check first to avoid false plane readings) ---
        is_dead = self._detect_gameover(frame, w, h)

        if is_dead:
            # Return a dead state with last known values or defaults
            pv = prev_state.plane_velocity if prev_state else 0.0
            px = prev_state.pipe_x if prev_state else 0.5
            gy = prev_state.gap_center_y if prev_state else 0.5
            py = prev_state.plane_y if prev_state else 0.5
            sc = prev_state.score if prev_state else 0
            return GameState(py, pv, px, gy, True, sc)

        # --- 2. Plane detection ---
        plane_y_px, plane_x_px = self._detect_plane(frame, w, h)

        # Normalise
        plane_y_norm = plane_y_px / h if plane_y_px is not None else 0.5
        plane_x_norm = plane_x_px / w if plane_x_px is not None else 0.2

        # Velocity estimate
        if self._prev_plane_y_px is not None and plane_y_px is not None:
            delta = (plane_y_px - self._prev_plane_y_px) / h
            velocity = float(np.clip(delta * 10, -1.0, 1.0))   # scale factor
        else:
            velocity = 0.0

        self._prev_plane_y_px = plane_y_px

        # --- 3. Pipe/obstacle detection ---
        pipe_x_px, gap_top_y_px, gap_bottom_y_px = self._detect_next_pipe(
            frame, w, h, plane_x_px or int(w * 0.2)
        )

        if pipe_x_px is not None:
            pipe_x_norm = (pipe_x_px - (plane_x_px or 0)) / w
            pipe_x_norm = float(np.clip(pipe_x_norm, 0.0, 1.0))
        else:
            pipe_x_norm = 1.0   # no pipe visible → treat as far away

        if gap_top_y_px is not None and gap_bottom_y_px is not None:
            gap_center_y_px = (gap_top_y_px + gap_bottom_y_px) / 2
            gap_center_y_norm = float(np.clip(gap_center_y_px / h, 0.0, 1.0))
        else:
            gap_center_y_norm = 0.5   # unknown → centre

        # --- 4. Score (optional OCR / digit template) ---
        score = self._detect_score(frame, w, h)

        return GameState(
            plane_y=float(np.clip(plane_y_norm, 0.0, 1.0)),
            plane_velocity=velocity,
            pipe_x=pipe_x_norm,
            gap_center_y=gap_center_y_norm,
            is_dead=False,
            score=score,
        )

    # ------------------------------------------------------------------
    # Internal detection methods
    # ------------------------------------------------------------------

    def _detect_gameover(self, frame: np.ndarray, w: int, h: int) -> bool:
        """
        Detect the game-over screen.
        Checks two heuristics:
          1. Pink/magenta pixels in the centre of frame (Game Over text)
          2. A bright white rectangular region (the modal card)
        """
        # Centre region where the Game Over modal appears
        cx, cy = w // 2, h // 2
        roi = frame[cy - 80:cy + 80, cx - 120:cx + 120]
        if roi.size == 0:
            return False

        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        pink_mask = cv2.inRange(hsv_roi, GAMEOVER_LOWER_HSV, GAMEOVER_UPPER_HSV)
        pink_ratio = np.count_nonzero(pink_mask) / pink_mask.size

        # Also check for large white modal background
        white_mask = cv2.inRange(
            hsv_roi,
            np.array([0, 0, 220]),
            np.array([180, 30, 255]),
        )
        white_ratio = np.count_nonzero(white_mask) / white_mask.size

        if self.debug:
            print(f"[Detector] GameOver — pink_ratio={pink_ratio:.3f}, white_ratio={white_ratio:.3f}")

        return pink_ratio > 0.005 and white_ratio > 0.10

    def _detect_plane(self, frame: np.ndarray, w: int, h: int) -> Tuple[Optional[float], Optional[float]]:
        """
        Detect the plane centre (y, x) in pixels.
        Primary method: dark pixel cluster detection (plane is a dark sprite on blue sky).
        Fallback: template matching.
        """
        # Restrict search to left third of frame where plane always lives
        search_w = int(w * 0.45)
        roi = frame[:, :search_w]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, PLANE_LOWER_HSV, PLANE_UPPER_HSV)

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            valid = [c for c in contours if cv2.contourArea(c) >= PLANE_MIN_AREA]
            if valid:
                largest = max(valid, key=cv2.contourArea)
                M = cv2.moments(largest)
                if M["m00"] > 0:
                    cx = M["m10"] / M["m00"]
                    cy = M["m01"] / M["m00"]
                    return cy, cx

        # Fallback: template matching
        if self._plane_template is not None:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            res = cv2.matchTemplate(gray, self._plane_template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > 0.6:
                th, tw = self._plane_template.shape[:2]
                cy = max_loc[1] + th // 2
                cx = max_loc[0] + tw // 2
                return float(cy), float(cx)

        # Unknown
        return None, None

    def _detect_next_pipe(
        self,
        frame: np.ndarray,
        w: int,
        h: int,
        plane_x_px: int,
    ) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        """
        Find the next pipe/cloud-column to the right of the plane.
        Returns (pipe_left_edge_x, gap_top_y, gap_bottom_y).

        The game uses white/off-white cloud columns:
          - Top pipe:    solid column from top of frame downward
          - Bottom pipe: solid column from bottom of frame upward
          - Gap:         the open sky between the two
        """
        # Exclude the left-side UI strip and area behind plane
        x_start = max(plane_x_px - 10, int(w * 0.05))
        roi_full = frame[:, x_start:]
        roi_w_offset = x_start

        hsv = cv2.cvtColor(roi_full, cv2.COLOR_BGR2HSV)

        # White cloud mask
        pipe_mask = cv2.inRange(hsv, PIPE_LOWER_HSV, PIPE_UPPER_HSV)

        # Remove sky pixels that happen to pass white threshold
        sky_mask = cv2.inRange(hsv, SKY_LOWER_HSV, SKY_UPPER_HSV)
        pipe_mask = cv2.bitwise_and(pipe_mask, cv2.bitwise_not(sky_mask))

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        pipe_mask = cv2.morphologyEx(pipe_mask, cv2.MORPH_CLOSE, kernel)
        pipe_mask = cv2.morphologyEx(pipe_mask, cv2.MORPH_OPEN, kernel)

        # Use column-wise summation to find vertical pipe columns
        # A pipe column has many white pixels across its entire height
        col_sum = np.sum(pipe_mask > 0, axis=0).astype(np.float32)

        # Smooth column sums
        col_sum_smooth = cv2.GaussianBlur(col_sum.reshape(1, -1), (1, 21), 0).flatten()

        # Find the leftmost column that is heavily pipe-covered (>30% of height)
        threshold = h * 0.30
        pipe_cols = np.where(col_sum_smooth > threshold)[0]

        if len(pipe_cols) == 0:
            if self.debug:
                print("[Detector] No pipe columns detected.")
            return None, None, None

        # The leading edge of the pipe is the leftmost matching column
        first_pipe_col = int(pipe_cols[0])
        pipe_x_abs = first_pipe_col + roi_w_offset

        # Determine which pixels in that column are pipe vs sky (the gap)
        pipe_col_pixels = pipe_mask[:, first_pipe_col]
        is_pipe = pipe_col_pixels > 0

        # Identify the gap: where is_pipe is False between top and bottom pipes
        # Find bottom of top pipe
        gap_top_y = None
        for y in range(h):
            if not is_pipe[y]:
                gap_top_y = y
                break

        # If the top pipe starts partway (some top rows are sky), search more carefully
        # Find contiguous False region (the gap)
        in_gap = False
        gap_start = None
        gap_end = None
        for y in range(h):
            if not is_pipe[y] and not in_gap:
                if y > 10:  # Skip very top of frame (sky header)
                    in_gap = True
                    gap_start = y
            elif is_pipe[y] and in_gap:
                gap_end = y
                break

        if gap_start is None:
            # Full column is pipe (shouldn't happen, but handle gracefully)
            return float(pipe_x_abs), None, None

        if gap_end is None:
            gap_end = h  # Gap reaches to bottom

        if self.debug:
            print(f"[Detector] Pipe at x={pipe_x_abs}, gap y={gap_start}–{gap_end}")

        return float(pipe_x_abs), float(gap_start), float(gap_end)

    def _detect_score(self, frame: np.ndarray, w: int, h: int) -> int:
        """
        Simple score detection: return 0 (extend with OCR if needed).
        The score coin/icon is at the top-center of the game area.
        """
        # TODO: integrate pytesseract or digit template matching for real score
        return 0

    # ------------------------------------------------------------------
    # Debug visualisation
    # ------------------------------------------------------------------

    def draw_debug(self, frame: np.ndarray, state: GameState) -> np.ndarray:
        """
        Return a copy of the frame with detection overlays drawn.
        Green box = plane, blue line = gap centre, red line = next pipe.
        """
        h, w = frame.shape[:2]
        out = frame.copy()

        if not state.is_dead:
            # Plane position
            plane_y_px = int(state.plane_y * h)
            plane_x_px = int(0.2 * w)  # approximate
            cv2.circle(out, (plane_x_px, plane_y_px), 8, (0, 255, 0), 2)

            # Gap centre horizontal line
            gap_y_px = int(state.gap_center_y * h)
            cv2.line(out, (0, gap_y_px), (w, gap_y_px), (255, 0, 0), 1)

            # Next pipe vertical line
            pipe_x_px = int(state.pipe_x * w + plane_x_px)
            pipe_x_px = min(pipe_x_px, w - 1)
            cv2.line(out, (pipe_x_px, 0), (pipe_x_px, h), (0, 0, 255), 1)

        # Status text
        cv2.putText(out,
            f"py={state.plane_y:.2f} v={state.plane_velocity:.2f} "
            f"px={state.pipe_x:.2f} gy={state.gap_center_y:.2f} "
            f"dead={state.is_dead}",
            (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        return out
