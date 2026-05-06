"""
browser/controller.py
---------------------
Sends keyboard/mouse inputs to the browser via Playwright CDP.
Does NOT require Chrome to have window focus.
"""

import time
from playwright.sync_api import Page


# ------------------------------------------------------------------
# Core game controls
# ------------------------------------------------------------------

def flap(page: Page) -> None:
    """
    Send a Space keypress to make the plane flap.
    Uses CDP — no window focus needed.
    """
    page.keyboard.press("Space")
    time.sleep(0.016)          # ~one frame at 60 fps, prevents double-flap


def click_play_again(page: Page) -> bool:
    """
    Click the 'Play Again' button after game-over.
    Returns True if the button was found and clicked, False otherwise.
    """
    try:
        # Try CSS selector for the pink 'Play Again' button
        btn = page.query_selector("text=Play Again")
        if btn:
            btn.click()
            print("[Controller] Clicked 'Play Again' button.")
            time.sleep(0.8)   # wait for restart animation
            return True
    except Exception as e:
        print(f"[Controller] click_play_again failed: {e}")

    return False


def dismiss_leaderboard(page: Page) -> None:
    """
    Dismiss the leaderboard overlay if it appears after game-over.
    The leaderboard has an X close button.
    """
    try:
        # Close button is the × icon in the leaderboard panel
        close_btn = page.query_selector(".leaderboard-close, [aria-label='Close'], button.close")
        if close_btn:
            close_btn.click()
            time.sleep(0.3)
            print("[Controller] Dismissed leaderboard.")
            return

        # Fallback: look for an X text node
        x_btn = page.query_selector("text=×")
        if x_btn:
            x_btn.click()
            time.sleep(0.3)
            print("[Controller] Dismissed leaderboard (×).")
    except Exception as e:
        print(f"[Controller] dismiss_leaderboard: {e}")


def restart_game(page: Page) -> None:
    """
    Full restart sequence:
    1. Dismiss leaderboard if present
    2. Click 'Play Again'
    3. Press Space to begin flying
    """
    dismiss_leaderboard(page)
    time.sleep(0.2)

    clicked = click_play_again(page)
    if not clicked:
        # Fallback: Space key restarts in many Flappy Bird variants
        page.keyboard.press("Space")
        time.sleep(0.5)

    # Press space once more to start flying (some implementations need this)
    time.sleep(0.3)
    page.keyboard.press("Space")
    time.sleep(0.5)
    print("[Controller] Game restarted.")


def wait_for_game_start(page: Page, timeout: float = 10.0) -> bool:
    """
    Wait until the game has left the 'tap to start' idle state.
    Heuristic: press Space and wait; the game starts immediately.
    Returns True when ready.
    """
    print("[Controller] Waiting for game to start...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        # Press Space — if we're on the start screen this begins the game
        page.keyboard.press("Space")
        time.sleep(0.3)
        return True
    print("[Controller] Warning: game start timeout.")
    return False


def focus_game(page: Page) -> None:
    """Click the game canvas to ensure it has keyboard focus."""
    try:
        canvas = page.query_selector("canvas")
        if canvas:
            canvas.click()
            time.sleep(0.1)
    except Exception:
        pass
