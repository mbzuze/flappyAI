"""
ai/neat_agent.py
----------------
NEAT genome evaluation loop and population management.

Evaluation strategy:
  - Each genome plays ONE game run in the live browser.
  - Fitness = frames_alive + 100 × pipes_cleared - 10 × early_death_penalty
  - After all genomes in a generation are evaluated, NEAT evolves the next generation.
  - A Checkpointer saves state every 5 generations so training can be resumed.
"""

import time
import pickle
from pathlib import Path
from typing import Optional

import neat
import numpy as np

from vision.capture import create_capture
from vision.detector import Detector, GameState
from browser.controller import flap, restart_game, wait_for_game_start, focus_game
from utils.logger import TrainingLogger
from utils.visualiser import Visualiser

CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints"
CONFIG_FILE    = Path(__file__).parent.parent / "config-feedforward.txt"
WINNER_FILE    = CHECKPOINT_DIR / "winner.pkl"

# Evaluation settings
MAX_FRAMES_PER_GENOME = 3000     # ~50 seconds at 60fps — safety cap
FRAME_SLEEP_S         = 0.016    # ~60 fps decision rate
FLAP_COOLDOWN_FRAMES  = 3        # prevent rapid-fire flapping

# Fitness constants
FITNESS_PER_FRAME     = 1
FITNESS_PER_PIPE      = 100
FITNESS_EARLY_DEATH   = -10      # penalty for dying before first pipe


# ------------------------------------------------------------------
# Global references shared with the eval function
# ------------------------------------------------------------------

_page = None
_capture = None
_detector: Optional[Detector] = None
_logger: Optional[TrainingLogger] = None
_visualiser: Optional[Visualiser] = None
_gen_number: int = 0


def set_globals(page, capture, detector, logger=None, visualiser=None):
    """Inject shared objects from main.py into this module."""
    global _page, _capture, _detector, _logger, _visualiser
    _page       = page
    _capture    = capture
    _detector   = detector
    _logger     = logger
    _visualiser = visualiser


# ------------------------------------------------------------------
# Single genome evaluation
# ------------------------------------------------------------------

def evaluate_genome(genome, config, genome_id: int = 0) -> float:
    """
    Run one genome through a complete game episode.
    Returns the fitness score.
    """
    net = neat.nn.FeedForwardNetwork.create(genome, config)

    fitness = 0.0
    frames_alive = 0
    pipes_cleared = 0
    last_score = 0
    prev_state: Optional[GameState] = None
    flap_cooldown = 0

    # Restart the game and wait for it to begin
    restart_game(_page)
    wait_for_game_start(_page)
    time.sleep(0.3)   # brief settle before first frame

    for frame_idx in range(MAX_FRAMES_PER_GENOME):
        try:
            # 1. Capture frame
            frame = _capture.grab()

            # 2. Extract game state
            state = _detector.process(frame, prev_state)

            # 3. Update debug visualiser
            if _visualiser and _visualiser.enabled:
                debug_frame = _detector.draw_debug(frame, state)
                _visualiser.show(
                    debug_frame,
                    genome_id=genome_id,
                    fitness=fitness,
                    gen=_gen_number,
                )

            # 4. Check for death
            if state.is_dead:
                if frames_alive < 60:    # died before first pipe
                    fitness += FITNESS_EARLY_DEATH
                break

            # 5. Update fitness: +1 per frame alive
            fitness += FITNESS_PER_FRAME
            frames_alive += 1

            # 6. Pipe clearance bonus (score increased)
            if state.score > last_score:
                new_pipes = state.score - last_score
                pipes_cleared += new_pipes
                fitness += FITNESS_PER_PIPE * new_pipes
                last_score = state.score

            # Fallback pipe detection via position heuristic
            # If the pipe_x was small last frame and is now large, we passed it
            if prev_state and prev_state.pipe_x < 0.05 and state.pipe_x > 0.5:
                # Pipe just passed — bonus if score didn't update via OCR
                if state.score == last_score:
                    pipes_cleared += 1
                    fitness += FITNESS_PER_PIPE
                    print(f"[Genome {genome_id}] Pipe cleared! (heuristic) pipes={pipes_cleared}")

            # 7. Build input vector (normalised)
            inputs = [
                state.plane_y,
                state.plane_velocity,
                state.pipe_x,
                state.gap_center_y,
            ]

            # 8. Forward pass
            output = net.activate(inputs)
            should_flap = output[0] > 0.5

            # 9. Execute flap with cooldown
            if should_flap and flap_cooldown <= 0:
                flap(_page)
                flap_cooldown = FLAP_COOLDOWN_FRAMES
            else:
                flap_cooldown = max(0, flap_cooldown - 1)

            prev_state = state
            time.sleep(FRAME_SLEEP_S)

        except KeyboardInterrupt:
            raise   # propagate Ctrl-C upward
        except Exception as e:
            print(f"[Genome {genome_id}] Frame error: {e}")
            time.sleep(0.1)
            continue

    print(f"[Genome {genome_id}] fitness={fitness:.0f}  frames={frames_alive}  pipes={pipes_cleared}")
    return fitness


# ------------------------------------------------------------------
# Population evaluation callback (called by NEAT each generation)
# ------------------------------------------------------------------

def eval_genomes(genomes, config):
    """NEAT callback — evaluate every genome in the current generation."""
    global _gen_number

    print(f"\n{'='*60}")
    print(f"  GENERATION {_gen_number}  ({len(genomes)} genomes)")
    print(f"{'='*60}")

    for genome_id, genome in genomes:
        try:
            genome.fitness = evaluate_genome(genome, config, genome_id)
        except KeyboardInterrupt:
            # Allow graceful exit
            print("\n[NEAT] Training interrupted by user.")
            raise
        except Exception as e:
            print(f"[NEAT] Genome {genome_id} evaluation failed: {e}")
            genome.fitness = 0.0

    # Log generation stats
    fitnesses = [g.fitness for _, g in genomes if g.fitness is not None]
    if _logger and fitnesses:
        _logger.log_generation(
            generation=_gen_number,
            best_fitness=max(fitnesses),
            avg_fitness=sum(fitnesses) / len(fitnesses),
            num_species=0,  # filled in by NEAT reporters
        )

    _gen_number += 1


# ------------------------------------------------------------------
# Training runner
# ------------------------------------------------------------------

def run_training(
    page,
    capture,
    detector,
    logger=None,
    visualiser=None,
    max_generations: int = 1000,
    checkpoint_gen: Optional[int] = None,
) -> neat.DefaultGenome:
    """
    Run NEAT training.
    Returns the winning genome when fitness_threshold is met.
    """
    set_globals(page, capture, detector, logger, visualiser)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        str(CONFIG_FILE),
    )

    # Resume from checkpoint or start fresh
    if checkpoint_gen is not None:
        ckpt_path = CHECKPOINT_DIR / f"neat-checkpoint-{checkpoint_gen}"
        if ckpt_path.exists():
            print(f"[NEAT] Resuming from checkpoint: {ckpt_path}")
            population = neat.Checkpointer.restore_checkpoint(str(ckpt_path))
        else:
            print(f"[NEAT] Checkpoint {ckpt_path} not found. Starting fresh.")
            population = neat.Population(config)
    else:
        population = neat.Population(config)

    # Reporters
    population.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    population.add_reporter(stats)
    population.add_reporter(
        neat.Checkpointer(
            generation_interval=5,
            filename_prefix=str(CHECKPOINT_DIR / "neat-checkpoint-"),
        )
    )

    print("[NEAT] Starting training loop...")
    winner = population.run(eval_genomes, n=max_generations)

    # Save winner
    with open(WINNER_FILE, "wb") as f:
        pickle.dump(winner, f)
    print(f"\n[NEAT] Training complete! Winner saved to {WINNER_FILE}")

    return winner


# ------------------------------------------------------------------
# Demo / inference runner
# ------------------------------------------------------------------

def run_demo(page, capture, detector, visualiser=None):
    """
    Load the best saved genome and play indefinitely without evolving.
    """
    if not WINNER_FILE.exists():
        # Try to find latest checkpoint
        ckpts = sorted(CHECKPOINT_DIR.glob("neat-checkpoint-*"))
        if not ckpts:
            raise FileNotFoundError(
                f"No winner.pkl or checkpoints found in {CHECKPOINT_DIR}. "
                "Run training first with: python main.py --train"
            )
        print(f"[Demo] No winner.pkl. Loading latest checkpoint: {ckpts[-1]}")
        population = neat.Checkpointer.restore_checkpoint(str(ckpts[-1]))
        config = neat.Config(
            neat.DefaultGenome, neat.DefaultReproduction,
            neat.DefaultSpeciesSet, neat.DefaultStagnation,
            str(CONFIG_FILE),
        )
        # Get the best genome from the checkpoint
        best = max(population.population.values(), key=lambda g: g.fitness or 0)
        winner = best
    else:
        with open(WINNER_FILE, "rb") as f:
            winner = pickle.load(f)
        config = neat.Config(
            neat.DefaultGenome, neat.DefaultReproduction,
            neat.DefaultSpeciesSet, neat.DefaultStagnation,
            str(CONFIG_FILE),
        )

    set_globals(page, capture, detector, visualiser=visualiser)
    print(f"[Demo] Running winner genome. Fitness was: {winner.fitness}")

    run = 0
    while True:
        run += 1
        print(f"\n[Demo] Run #{run}")
        try:
            score = evaluate_genome(winner, config, genome_id=0)
            print(f"[Demo] Run #{run} finished. Score: {score:.0f}")
        except KeyboardInterrupt:
            print("\n[Demo] Stopped.")
            break
