"""
browser/launcher.py
-------------------
Launches Chrome with remote debugging and connects Playwright via CDP.
Returns a live Playwright Page object pointed at the game URL.
"""

import subprocess
import time
import sys
import os
from pathlib import Path
from playwright.sync_api import sync_playwright, Page, Browser

GAME_URL = "https://flappy.flysafair.co.za/"
DEBUG_PORT = 9222

# Common Chrome binary paths
CHROME_PATHS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Users\{username}\AppData\Local\Google\Chrome\Application\chrome.exe".format(
        username=os.environ.get("USERNAME", "")
    ),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium-browser",
    "/usr/bin/chromium",
]

USER_DATA_DIR = str(Path.home() / "ChromeDebugProfile")


def find_chrome() -> str:
    """Find the Chrome binary on the current OS."""
    for path in CHROME_PATHS:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Google Chrome not found. Please install Chrome or set CHROME_PATH "
        "environment variable to the chrome executable path."
    )


def launch_chrome(headless: bool = False) -> subprocess.Popen:
    """
    Launch Chrome with remote debugging on port 9222.
    Returns the subprocess handle.
    """
    chrome_path = os.environ.get("CHROME_PATH") or find_chrome()

    flags = [
        chrome_path,
        f"--remote-debugging-port={DEBUG_PORT}",
        f"--user-data-dir={USER_DATA_DIR}",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-popup-blocking",
        "--disable-infobars",
        "--window-size=1024,900",
        "--window-position=0,0",
    ]

    if headless:
        flags.append("--headless=new")

    print(f"[Launcher] Launching Chrome: {chrome_path}")
    proc = subprocess.Popen(
        flags,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    print(f"[Launcher] Waiting for Chrome to start (PID {proc.pid})...")
    time.sleep(2.5)

    return proc


def connect_playwright(playwright_instance) -> tuple:
    """
    Connect Playwright to the running Chrome via CDP.
    Returns (browser, context, page).
    """
    retries = 5
    for attempt in range(retries):
        try:
            browser: Browser = playwright_instance.chromium.connect_over_cdp(
                f"http://localhost:{DEBUG_PORT}"
            )
            context = browser.contexts[0]
            page: Page = context.pages[0]
            print("[Launcher] Connected to Chrome via CDP.")
            return browser, context, page
        except Exception as e:
            if attempt < retries - 1:
                print(f"[Launcher] CDP connection attempt {attempt + 1} failed: {e}. Retrying...")
                time.sleep(1.5)
            else:
                raise RuntimeError(
                    f"Failed to connect to Chrome after {retries} attempts. "
                    "Ensure Chrome is running with --remote-debugging-port=9222"
                ) from e


def navigate_to_game(page: Page) -> None:
    """Navigate the page to the game URL and wait for it to load."""
    print(f"[Launcher] Navigating to {GAME_URL}")
    page.goto(GAME_URL, wait_until="domcontentloaded", timeout=30_000)

    # Wait for the canvas or game container to be present
    try:
        page.wait_for_selector("canvas", timeout=15_000)
        print("[Launcher] Game canvas detected.")
    except Exception:
        # Some games embed in an iframe – fallback check
        try:
            page.wait_for_selector("iframe", timeout=5_000)
            print("[Launcher] Game iframe detected.")
        except Exception:
            print("[Launcher] Warning: neither canvas nor iframe found. Proceeding anyway.")

    # Extra wait to ensure assets load
    time.sleep(1.5)
    print("[Launcher] Game page loaded.")


def setup_browser(playwright_instance, headless: bool = False):
    """
    Full setup: launch Chrome, connect Playwright, navigate to game.
    Returns (chrome_proc, browser, page).
    """
    chrome_proc = launch_chrome(headless=headless)
    browser, context, page = connect_playwright(playwright_instance)
    navigate_to_game(page)
    return chrome_proc, browser, page
