# BLUEPRINT: AI Agent to Play Flappy Bird (FlySafair) in Google Chrome
## Stack: Python + Playwright + OpenCV + NEAT-Python

---

## OVERVIEW

Build an AI agent that autonomously plays the Flappy Bird clone at `flappy.flysafair.co.za` inside Google Chrome. The agent uses computer vision to extract game state from the live browser screen, feeds that state into a NEAT-evolved neural network, and issues keyboard inputs back to the browser via Playwright's Chrome DevTools Protocol (CDP). Training runs inside the live browser. No game source code modification is required.

---

## SYSTEM ARCHITECTURE

```
┌─────────────────────────────────────────────────────────────┐
│                        MAIN LOOP                            │
│                                                             │
│  Chrome Browser (Playwright CDP)                            │
│        │                                                    │
│        ▼                                                    │
│  Screenshot Capture (mss / Playwright)                      │
│        │                                                    │
│        ▼                                                    │
│  OpenCV Frame Processor                                     │
│   - Crop game window                                        │
│   - Detect plane (colour mask / template match)             │
│   - Detect pipe gaps (contour detection)                    │
│   - Extract: plane_y, plane_velocity, pipe_x, gap_y         │
│        │                                                    │
│        ▼                                                    │
│  NEAT Neural Network (neat-python)                          │
│   - Inputs:  4 floats (normalised state)                    │
│   - Outputs: 1 float  (>0.5 = flap)                        │
│        │                                                    │
│        ▼                                                    │
│  Action Executor (Playwright keyboard.press("Space"))       │
│        │                                                    │
│        ▼                                                    │
│  Reward / Fitness Tracker                                   │
│   - frames alive + pipes cleared                            │
│        │                                                    │
│        └──────────────── loop until death ─────────────────┘
│                                                             │
│  NEAT Population Manager                                    │
│   - After all genomes die → evolve next generation          │
│   - Repeat until fitness threshold met                      │
└─────────────────────────────────────────────────────────────┘
```

---

## PROJECT STRUCTURE

```
flappy_ai/
│
├── main.py                   # Entry point — launches training loop
├── config-feedforward.txt    # NEAT hyperparameter config file
│
├── browser/
│   ├── __init__.py
│   ├── launcher.py           # Launches Chrome via Playwright CDP
│   └── controller.py         # Sends keyboard/mouse events to browser
│
├── vision/
│   ├── __init__.py
│   ├── capture.py            # Grabs browser screenshot as numpy array
│   ├── detector.py           # OpenCV: detects plane + pipe positions
│   └── calibrator.py         # One-time tool to set ROI coordinates
│
├── ai/
│   ├── __init__.py
│   ├── neat_agent.py         # NEAT genome evaluation + population loop
│   └── state.py              # GameState dataclass
│
├── utils/
│   ├── __init__.py
│   ├── logger.py             # Logs generation stats to console/file
│   └── visualiser.py         # Optional: draws debug overlay on frame
│
├── checkpoints/              # NEAT saves best genome here periodically
└── requirements.txt
```

---

## REQUIREMENTS

### requirements.txt
```
playwright==1.44.0
opencv-python==4.9.0.80
neat-python==0.92
numpy==1.26.4
mss==9.0.1
Pillow==10.3.0
```

### System Requirements
- Python 3.10+
- Google Chrome (stable channel)
- OS: Windows 10/11, macOS 13+, or Ubuntu 22.04+
- RAM: 4 GB minimum (8 GB recommended for parallel vision)
- GPU: Not required for NEAT (CPU-only training is fine)

### Installation Commands
```bash
pip install -r requirements.txt
playwright install chromium
```

---

## MODULE 1 — BROWSER LAUNCHER (`browser/launcher.py`)

**Purpose:** Launch Chrome with remote debugging enabled and return a Playwright Page object pointed at the game URL.

**Behaviour:**
- Start Chrome with `--remote-debugging-port=9222`
- Connect Playwright over CDP to that port
- Navigate to `https://flappy.flysafair.co.za`
- Wait until the canvas or game element is visible
- Return the `page` object for use by the controller

**Key Playwright calls:**
```python
browser = playwright.chromium.connect_over_cdp("http://localhost:9222")
context = browser.contexts[0]
page = context.pages[0]
page.goto("https://flappy.flysafair.co.za")
page.wait_for_selector("canvas")   # adjust selector to actual game element
```

**Notes:**
- Chrome must be launched BEFORE Playwright connects. Use `subprocess.Popen` to launch Chrome first, then sleep 1–2 seconds before connecting.
- On Windows the Chrome binary is typically at:
  `C:\Program Files\Google\Chrome\Application\chrome.exe`
- On macOS:
  `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`

---

## MODULE 2 — CONTROLLER (`browser/controller.py`)

**Purpose:** Send game inputs to the browser without requiring window focus.

**Functions required:**
- `flap(page)` — sends a `Space` keydown event via CDP
- `restart_game(page)` — sends `Space` or clicks to restart after game over
- `wait_for_game_start(page)` — waits for the game to enter its playing state

**Implementation notes:**
- Use `page.keyboard.press("Space")` — this sends the event directly through CDP and does NOT require Chrome to be the focused window
- Do NOT use `pyautogui` — it requires window focus and is OS-dependent
- Add a small sleep after flap (~16ms = one frame at 60fps) to prevent double-flap

---

## MODULE 3 — SCREEN CAPTURE (`vision/capture.py`)

**Purpose:** Capture the current game frame as a numpy array for OpenCV processing.

**Two options (choose one):**

**Option A — Playwright screenshot (simpler, ~80ms latency):**
```python
screenshot_bytes = page.screenshot()
img = cv2.imdecode(np.frombuffer(screenshot_bytes, np.uint8), cv2.IMREAD_COLOR)
```

**Option B — mss direct screen capture (faster, ~15ms latency, recommended):**
```python
import mss
sct = mss.mss()
monitor = {"top": TOP, "left": LEFT, "width": WIDTH, "height": HEIGHT}
frame = np.array(sct.grab(monitor))
frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
```

**For Option B:** you must first calibrate the exact pixel coordinates of the game window. Use `calibrator.py` (see Module 4) to record these once.

**Output:** BGR numpy array of shape `(H, W, 3)`

---

## MODULE 4 — CALIBRATOR (`vision/calibrator.py`)

**Purpose:** One-time utility to record the bounding box of the game canvas on screen.

**Behaviour:**
- Display a crosshair overlay or print mouse coordinates
- User clicks the top-left and bottom-right corners of the game area
- Save pixel coordinates to `calibration.json`
- All other modules read from `calibration.json` at startup

**Fields to save:**
```json
{
  "game_left": 548,
  "game_top": 30,
  "game_width": 420,
  "game_height": 750
}
```

---

## MODULE 5 — DETECTOR (`vision/detector.py`)

**Purpose:** Extract game state variables from a raw frame using OpenCV.

### 5A — Plane Detection

**Method: HSV Colour Masking**
- The FlySafair plane has distinctive pink/magenta colouring
- Convert frame to HSV
- Apply a colour mask for the plane's primary colour
- Find contours → largest contour = plane
- Extract bounding box centre → `plane_x`, `plane_y`

**HSV range for pink/magenta (tune as needed):**
```python
lower = np.array([140, 100, 100])
upper = np.array([170, 255, 255])
```

**Fallback:** Template matching using a saved 30×20px crop of the plane sprite (`assets/plane_template.png`).

### 5B — Pipe Detection

**Method: Contour Detection on Masked Columns**
- Pipes are teal/dark coloured vertical rectangles
- Apply colour mask for pipe colour
- Find all rectangular contours above a minimum area threshold
- Sort contours by X position
- The first contour with X > plane_x is the "next pipe"
- Calculate:
  - `pipe_x` = left edge of next pipe
  - `gap_top_y` = bottom of top pipe
  - `gap_bottom_y` = top of bottom pipe
  - `gap_center_y` = (gap_top_y + gap_bottom_y) / 2

### 5C — Game Over Detection

**Method: Template match or pixel sampling**
- Sample a known pixel that only appears on the game-over screen (e.g. a "tap to restart" text area)
- Or template-match a cropped game-over banner
- Return boolean `is_dead`

### 5D — Score Detection (optional)

**Method: OCR**
- Crop the score region (top-centre of game)
- Use `pytesseract` or a simple digit template matcher
- Return integer `score`

### Output GameState dataclass:

```python
@dataclass
class GameState:
    plane_y: float          # normalised 0.0–1.0 (0=top, 1=bottom)
    plane_velocity: float   # estimated from delta(plane_y) per frame; normalised -1.0–1.0
    pipe_x: float           # normalised distance to next pipe 0.0–1.0
    gap_center_y: float     # normalised gap centre 0.0–1.0
    is_dead: bool
    score: int
```

**All spatial values MUST be normalised** (divided by frame height/width) before being fed to the neural network.

---

## MODULE 6 — NEAT AGENT (`ai/neat_agent.py`)

### 6A — NEAT Configuration (`config-feedforward.txt`)

Key parameters to set:

```ini
[NEAT]
fitness_criterion     = max
fitness_threshold     = 10000
pop_size              = 50
reset_on_extinction   = True

[DefaultGenome]
num_inputs            = 4       # plane_y, plane_velocity, pipe_x, gap_center_y
num_outputs           = 1       # flap decision
num_hidden            = 0       # start with 0; NEAT adds hidden nodes as needed
activation_default    = tanh
activation_mutate_rate = 0.0
activation_options    = tanh

feed_forward          = True
initial_connection    = full

# Mutation rates
node_add_prob         = 0.2
node_delete_prob      = 0.2
conn_add_prob         = 0.5
conn_delete_prob      = 0.5
weight_mutate_rate    = 0.8
weight_replace_rate   = 0.1
weight_max_value      = 30
weight_min_value      = -30

[DefaultSpeciesSet]
compatibility_threshold = 3.0

[DefaultStagnation]
max_stagnation        = 20
species_elitism       = 2

[DefaultReproduction]
elitism               = 2
survival_threshold    = 0.2
```

### 6B — Genome Evaluation Loop

For each genome in the population:

```
1. Reset game (press Space or click restart)
2. Wait for game to start (detect plane in start position)
3. Begin frame loop:
   a. Capture frame
   b. Run detector → GameState
   c. If is_dead: break loop
   d. Build input vector: [plane_y, plane_velocity, pipe_x, gap_center_y]
   e. Feed to genome's neural network → output float
   f. If output > 0.5: call flap()
   g. Increment fitness: +1 per frame alive
   h. If score increased: fitness += 100 * pipes_cleared
   i. Sleep ~16ms (maintain ~60fps decision rate)
4. Record genome.fitness
```

### 6C — Population Loop

```python
import neat

config = neat.Config(neat.DefaultGenome, neat.DefaultReproduction,
                     neat.DefaultSpeciesSet, neat.DefaultStagnation,
                     "config-feedforward.txt")

population = neat.Population(config)
population.add_reporter(neat.StdOutReporter(True))
population.add_reporter(neat.StatisticsReporter())
population.add_reporter(neat.Checkpointer(5))   # save every 5 generations

winner = population.run(eval_genomes, n=1000)   # run up to 1000 generations
```

### 6D — Fitness Function Design

| Event | Fitness Delta |
|---|---|
| Each frame alive | +1 |
| Each pipe cleared | +100 |
| Dying within 1st pipe | -10 (optional penalty) |

Do NOT reward being close to the gap centre — this creates oscillation. Reward survival time and pipe clearance only.

---

## MODULE 7 — MAIN ENTRY POINT (`main.py`)

**Responsibilities:**
1. Read `calibration.json` (abort with clear error if missing — tell user to run calibrator first)
2. Launch Chrome subprocess
3. Sleep 2 seconds
4. Connect Playwright CDP
5. Navigate to game URL
6. Initialise mss capture with calibrated coordinates
7. Start NEAT population run
8. On completion: save winner genome to `checkpoints/winner.pkl`
9. Optionally: load winner and run inference-only demo mode

**Command-line flags to support:**
- `--calibrate` — run the calibrator utility and exit
- `--train` — run NEAT training (default)
- `--demo` — load best genome from checkpoint and play without evolving
- `--generation N` — resume training from checkpoint N

---

## MODULE 8 — LOGGER & VISUALISER (optional but recommended)

### Logger (`utils/logger.py`)
- Log to console: generation number, best fitness, average fitness, species count
- Log to CSV: `training_log.csv` with one row per generation

### Visualiser (`utils/visualiser.py`)
- Open a secondary OpenCV window showing the live frame
- Draw bounding box around detected plane (green)
- Draw horizontal line at detected gap centre (blue)
- Draw vertical line at next pipe X (red)
- Show current genome ID, fitness, generation in top-left corner
- Toggle with `V` key during training

---

## GAME-SPECIFIC NOTES FOR FLAPPY.FLYSAFAIR.CO.ZA

Based on the screenshot provided:

| Observation | Detail |
|---|---|
| Game area | Vertically oriented (~420×750px viewport) |
| Plane sprite | Small pixel-art plane with pink/magenta tones |
| Background | Sky blue gradient — good contrast for pipe detection |
| Control | `Space` bar OR screen tap to flap |
| Game start | "Tap or press Space to fly" prompt visible before play |
| UI elements | Trophy icon (top-left), Settings + Sound icons (top-right) — exclude from detection ROI |
| Obstacles | Likely cloud/mountain themed columns at bottom and top |

**Colour calibration will be needed on first run** — run the calibrator in a still frame to sample exact HSV values for:
- The plane sprite
- The pipe/obstacle colour
- The sky background (to exclude)
- The game-over overlay

---

## SEQUENCE: COMPLETE SETUP & RUN

```bash
# 1. Clone / create project folder
mkdir flappy_ai && cd flappy_ai

# 2. Install dependencies
pip install -r requirements.txt
playwright install chromium

# 3. Launch Chrome manually with debugging port
"C:\Program Files\Google\Chrome\Application\chrome.exe" --remote-debugging-port=9222 --user-data-dir="C:\ChromeDebug"
# (adjust path for your OS)

# 4. In a new terminal, run calibrator
python main.py --calibrate
# Click top-left and bottom-right of the game window when prompted

# 5. Run training
python main.py --train

# 6. After training, watch the best genome play
python main.py --demo
```

---

## KNOWN CHALLENGES & MITIGATIONS

| Challenge | Mitigation |
|---|---|
| Velocity not directly readable | Estimate by tracking delta(plane_y) between consecutive frames |
| Game restarts need timing | After death, wait 500ms before sending restart input — game has a brief animation |
| Detection fails on game-over screen | Check for game-over FIRST before extracting plane position |
| Pipe colour similar to background | Tune HSV mask carefully; use morphological dilation to clean up mask noise |
| Flap timing lag | Keep vision pipeline under 10ms; use mss (Option B) not Playwright screenshots |
| NEAT stagnates early | Increase `compatibility_threshold` to allow more species diversity |
| Chrome disconnects | Wrap evaluation loop in try/except; reconnect and restart genome on exception |

---

## EXPECTED TRAINING TIMELINE

| Generation | Expected Behaviour |
|---|---|
| 1–5 | Random flapping, most die immediately |
| 5–15 | Some genomes learn to stay airborne |
| 15–30 | First pipe clearances appear |
| 30–60 | Consistent 1–5 pipe clearance |
| 60–150 | Scores of 10–50 pipes reliably |
| 150+ | Near-perfect play (if fitness threshold not triggered earlier) |

Times are approximate — results vary with population size and game speed.

---

## EXTENDING THE SYSTEM (future work)

- **Second pipe lookahead:** Add `pipe2_x`, `pipe2_gap_y` as inputs (6 inputs total) for smoother navigation
- **Speed adaptation:** Detect current game speed and normalise pipe_x accordingly if speed increases with score
- **Parallel genomes:** Run multiple Chrome tabs simultaneously to evaluate N genomes in parallel (requires multi-threading)
- **DQN upgrade:** Replace NEAT with a DQN once the vision pipeline is proven — use the same GameState as the observation space
- **Headless mode:** Once trained, switch to `chromium.launch(headless=True)` for faster inference

---

*End of Blueprint*
