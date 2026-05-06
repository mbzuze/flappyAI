"""
utils/visualiser.py
-------------------
Optional real-time debug overlay window.
Shows the live game frame with detection annotations,
plus current genome/fitness/generation info.

Toggle with V key during training (handled in main.py's keyboard listener).
"""

import cv2
import numpy as np


class Visualiser:
    def __init__(self, window_name: str = "FlappyAI — Debug View"):
        self._window = window_name
        self.enabled = False
        self._created = False

    def enable(self) -> None:
        self.enabled = True
        if not self._created:
            cv2.namedWindow(self._window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self._window, 480, 720)
            self._created = True
        print("[Visualiser] Debug view enabled.")

    def disable(self) -> None:
        self.enabled = False
        if self._created:
            cv2.destroyWindow(self._window)
            self._created = False
        print("[Visualiser] Debug view disabled.")

    def toggle(self) -> None:
        if self.enabled:
            self.disable()
        else:
            self.enable()

    def show(
        self,
        frame: np.ndarray,
        genome_id: int = 0,
        fitness: float = 0.0,
        gen: int = 0,
    ) -> None:
        """Display the annotated frame with stats overlay."""
        if not self.enabled:
            return

        display = frame.copy()

        # Stats overlay — top left
        lines = [
            f"Generation : {gen}",
            f"Genome ID  : {genome_id}",
            f"Fitness    : {fitness:.1f}",
        ]
        for i, text in enumerate(lines):
            y = 20 + i * 22
            # Shadow for readability
            cv2.putText(display, text, (6, y + 1),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
            cv2.putText(display, text, (5, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

        cv2.imshow(self._window, display)
        # Process GUI events; 1 ms wait lets OpenCV render without blocking
        key = cv2.waitKey(1) & 0xFF
        if key == ord("v"):
            self.toggle()

    def close(self) -> None:
        if self._created:
            cv2.destroyWindow(self._window)
            self._created = False
