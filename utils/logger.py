"""
utils/logger.py
---------------
Logs NEAT training statistics to the console and to a CSV file.
"""

import csv
import time
from pathlib import Path
from datetime import datetime

LOG_DIR = Path(__file__).parent.parent / "logs"


class TrainingLogger:
    def __init__(self, csv_filename: str = "training_log.csv"):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self._csv_path = LOG_DIR / csv_filename
        self._session_start = time.time()

        # Write CSV header if file is new
        write_header = not self._csv_path.exists()
        self._csv_file = open(self._csv_path, "a", newline="", buffering=1)
        self._writer = csv.writer(self._csv_file)
        if write_header:
            self._writer.writerow([
                "timestamp", "generation", "best_fitness",
                "avg_fitness", "num_species", "elapsed_s",
            ])
        print(f"[Logger] Logging to {self._csv_path}")

    def log_generation(
        self,
        generation: int,
        best_fitness: float,
        avg_fitness: float,
        num_species: int,
    ) -> None:
        elapsed = time.time() - self._session_start
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self._writer.writerow([
            ts, generation, f"{best_fitness:.2f}",
            f"{avg_fitness:.2f}", num_species, f"{elapsed:.1f}",
        ])

        print(
            f"[Logger] Gen {generation:4d} | "
            f"Best: {best_fitness:8.1f} | "
            f"Avg: {avg_fitness:7.1f} | "
            f"Species: {num_species} | "
            f"Elapsed: {elapsed:.0f}s"
        )

    def close(self) -> None:
        self._csv_file.close()
        print(f"[Logger] Closed log file: {self._csv_path}")
