# FlappyAI — NEAT Bot for flappy.flysafair.co.za

An AI agent that autonomously plays the FlySafair Flappy Bird clone using:
- **NEAT-Python** — Neuroevolution of Augmenting Topologies
- **OpenCV** — Real-time computer vision for game state extraction
- **Playwright** — Browser automation via Chrome DevTools Protocol (CDP)
- **mss** — Ultra-fast screen capture (~15ms latency)

---

## Quick Start

### 1. Prerequisites

- Python 3.10+
- Google Chrome (stable)

### 2. Install Dependencies

```bash
cd flappyAI
pip install -r requirements.txt
playwright install chromium
```

### 3. Calibrate the Game Window

```bash
python main.py --calibrate
```

A screenshot of your screen will open. Click the **top-left** then **bottom-right** corner of the game canvas. Press **Enter** to save.

> **Tip:** On first run without calibration, the system will attempt auto-calibration via Playwright's element detection.

### 4. (Optional) Tune Detection Colours

The game uses a unique visual style. Run the colour tuner to verify HSV masks look correct for your screen:

```bash
python main.py --tune-colours
```

Adjust sliders until the **Plane Mask** isolates the aircraft sprite and the **Pipe Mask** isolates the cloud columns. Press **S** to save.

### 5. Train the AI

```bash
python main.py --train
```

Training will run up to 1000 generations. Checkpoints are saved every 5 generations to the `checkpoints/` folder.

**Optional flags:**
```bash
python main.py --train --debug        # Show live debug visualiser window
python main.py --train --max-gen 500  # Stop after 500 generations
python main.py --train --generation 25  # Resume from checkpoint 25
```

### 6. Watch the Best Genome Play

```bash
python main.py --demo
```

---

## Project Structure

```
flappyAI/
├── main.py                    # Entry point with CLI flags
├── config-feedforward.txt     # NEAT hyperparameters
├── requirements.txt
├── calibration.json           # Created by --calibrate (auto or manual)
├── colour_config.json         # Created by --tune-colours (optional)
│
├── browser/
│   ├── launcher.py            # Chrome subprocess + Playwright CDP connection
│   └── controller.py          # Space/click events; restart; leaderboard dismiss
│
├── vision/
│   ├── capture.py             # mss fast capture + Playwright fallback
│   ├── calibrator.py          # Auto + interactive calibration
│   └── detector.py            # OpenCV: plane pos, pipe gaps, game-over, score
│
├── ai/
│   ├── neat_agent.py          # NEAT population loop, genome eval, demo mode
│   └── state.py               # GameState re-export
│
├── utils/
│   ├── logger.py              # Console + CSV training log
│   ├── visualiser.py          # Debug OpenCV window with overlays
│   └── colour_tuner.py        # Interactive HSV slider tuner
│
├── assets/
│   └── plane_template.png     # (optional) template for fallback matching
│
├── checkpoints/               # NEAT checkpoints (auto-created)
└── logs/                      # training_log.csv (auto-created)
```

---

## Architecture Overview

```
Chrome Browser (Playwright CDP)
        │
        ▼
mss Screen Capture (~15ms)
        │
        ▼
OpenCV Detector
  ├── Plane: dark-pixel HSV mask → contour centroid
  ├── Pipes: white-cloud HSV mask → column sum → gap region
  └── GameOver: pink pixel density in centre ROI
        │
        ▼
NEAT Neural Network
  Inputs:  [plane_y, plane_velocity, pipe_x, gap_center_y]
  Outputs: [flap_decision > 0.5]
        │
        ▼
Playwright keyboard.press("Space")
        │
        ▼
Fitness Tracker
  +1 per frame alive
  +100 per pipe cleared
  -10 early death penalty
```

---

## Expected Training Timeline

| Generation | Expected Behaviour |
|---|---|
| 1–5 | Random flapping, most die immediately |
| 5–15 | Some genomes learn to stay airborne |
| 15–30 | First pipe clearances appear |
| 30–60 | Consistent 1–5 pipe clearance |
| 60–150 | Scores of 10–50 pipes reliably |
| 150+ | Near-perfect play |

---

## Troubleshooting

| Problem | Solution |
|---|---|
| "Chrome not found" | Set `CHROME_PATH` env variable to your chrome.exe path |
| Detection looks wrong | Run `--tune-colours` and save updated HSV ranges |
| Training stagnates | Increase `compatibility_threshold` in config-feedforward.txt |
| Chrome disconnects | Training auto-retries; check `logs/training_log.csv` |
| Leaderboard blocks restart | The controller auto-dismisses it; if it persists, check the selector in `controller.py` |
| Very slow frame capture | Ensure `calibration.json` exists so mss backend is used |

---

## Extending the System

- **Score OCR**: Integrate `pytesseract` in `detector._detect_score()` for accurate score reading
- **Second pipe lookahead**: Add `pipe2_x, pipe2_gap_y` as inputs (change `num_inputs` in config to 6)
- **DQN upgrade**: Replace NEAT with DQN using the same `GameState` observation space
- **Parallel genomes**: Run multiple Chrome tabs in threads to evaluate N genomes simultaneously
