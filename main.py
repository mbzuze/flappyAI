"""
main.py
-------
Entry point for the FlappyAI system.

Usage:
  python main.py --calibrate        # Record game window coordinates
  python main.py --train            # Run NEAT training (default)
  python main.py --demo             # Watch the best saved genome play
  python main.py --generation N     # Resume training from checkpoint N
  python main.py --tune-colours     # Interactive HSV colour tuner
  python main.py --debug            # Train with debug visualiser enabled
  python main.py --headless         # Launch Chrome in headless mode (training only)
"""

import argparse
import sys
import time
import signal
from pathlib import Path

# Graceful exit on Ctrl-C
_chrome_proc = None


def _signal_handler(sig, frame):
    print("\n[Main] Interrupted. Cleaning up...")
    if _chrome_proc and _chrome_proc.poll() is None:
        _chrome_proc.terminate()
    sys.exit(0)


signal.signal(signal.SIGINT, _signal_handler)


def parse_args():
    parser = argparse.ArgumentParser(
        description="FlappyAI — NEAT bot for flappy.flysafair.co.za"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate",    action="store_true",
                      help="Run the screen calibration utility and exit")
    mode.add_argument("--train",        action="store_true",
                      help="Run NEAT training (default if no flag given)")
    mode.add_argument("--demo",         action="store_true",
                      help="Run the best saved genome in demo mode")
    mode.add_argument("--tune-colours", action="store_true",
                      help="Open interactive HSV colour tuner")

    parser.add_argument("--generation", type=int, default=None, metavar="N",
                        help="Resume training from checkpoint generation N")
    parser.add_argument("--debug",      action="store_true",
                        help="Enable debug visualisation window during training")
    parser.add_argument("--headless",   action="store_true",
                        help="Launch Chrome in headless mode")
    parser.add_argument("--max-gen",    type=int, default=1000,
                        help="Maximum number of NEAT generations (default: 1000)")
    parser.add_argument("--no-log",     action="store_true",
                        help="Disable CSV training log")

    return parser.parse_args()


def check_calibration() -> dict | None:
    """Check if calibration.json exists; return its contents or None."""
    cal_file = Path("calibration.json")
    if cal_file.exists():
        import json
        with open(cal_file) as f:
            return json.load(f)
    return None


def main():
    global _chrome_proc

    args = parse_args()

    # Default mode: train
    if not any([args.calibrate, args.train, args.demo,
                getattr(args, "tune_colours", False)]):
        args.train = True

    # ----------------------------------------------------------------
    # Import modules (after arg parsing, to give fast help output)
    # ----------------------------------------------------------------
    from playwright.sync_api import sync_playwright
    from browser.launcher import setup_browser
    from vision.capture import create_capture, load_calibration
    from vision.calibrator import run_calibration, auto_calibrate_from_playwright
    from vision.detector import Detector
    from utils.logger import TrainingLogger
    from utils.visualiser import Visualiser

    # ----------------------------------------------------------------
    # MODE: --calibrate
    # ----------------------------------------------------------------
    if args.calibrate:
        print("\n[Main] === CALIBRATION MODE ===")
        with sync_playwright() as pw:
            _chrome_proc, browser, page = setup_browser(pw, headless=False)
            cal = auto_calibrate_from_playwright(page)
            if not cal:
                cal = run_calibration(page)
        if _chrome_proc.poll() is None:
            _chrome_proc.terminate()
        print("[Main] Calibration complete. Run 'python main.py --train' to start training.")
        return

    # ----------------------------------------------------------------
    # All other modes require calibration
    # ----------------------------------------------------------------
    cal = check_calibration()
    if cal is None and not args.headless:
        print(
            "\n[Main] ERROR: calibration.json not found!\n"
            "Run the calibrator first:\n\n"
            "  python main.py --calibrate\n"
        )
        # Auto-calibrate on first run
        print("[Main] Attempting automatic calibration on first run...")
        with sync_playwright() as pw:
            _chrome_proc, browser, page = setup_browser(pw, headless=False)
            cal = auto_calibrate_from_playwright(page)
            if not cal:
                print("[Main] Auto-calibration failed. Please run --calibrate manually.")
                if _chrome_proc.poll() is None:
                    _chrome_proc.terminate()
                sys.exit(1)

    # ----------------------------------------------------------------
    # MODE: --tune-colours
    # ----------------------------------------------------------------
    if getattr(args, "tune_colours", False):
        print("\n[Main] === COLOUR TUNER MODE ===")
        from utils.colour_tuner import run_colour_tuner
        with sync_playwright() as pw:
            _chrome_proc, browser, page = setup_browser(pw, headless=False)
            capture = create_capture(page)
            run_colour_tuner(capture)
            capture.close()
        if _chrome_proc.poll() is None:
            _chrome_proc.terminate()
        return

    # ----------------------------------------------------------------
    # Main session: TRAIN or DEMO
    # ----------------------------------------------------------------
    logger     = TrainingLogger() if not args.no_log else None
    visualiser = Visualiser()

    with sync_playwright() as pw:
        _chrome_proc, browser, page = setup_browser(pw, headless=args.headless)

        # Create screen capture backend
        capture  = create_capture(page)
        detector = Detector(cal)
        detector.debug = args.debug

        if args.debug:
            visualiser.enable()

        try:
            if args.demo:
                print("\n[Main] === DEMO MODE ===")
                from ai.neat_agent import run_demo
                run_demo(page, capture, detector, visualiser=visualiser)

            else:   # --train (default)
                print("\n[Main] === TRAINING MODE ===")
                from ai.neat_agent import run_training
                run_training(
                    page=page,
                    capture=capture,
                    detector=detector,
                    logger=logger,
                    visualiser=visualiser,
                    max_generations=args.max_gen,
                    checkpoint_gen=args.generation,
                )

        except KeyboardInterrupt:
            print("\n[Main] Training stopped by user.")
        finally:
            capture.close()
            if logger:
                logger.close()
            visualiser.close()

    if _chrome_proc and _chrome_proc.poll() is None:
        _chrome_proc.terminate()

    print("[Main] Done.")


if __name__ == "__main__":
    main()
