"""
utils/logger.py — Centralized experiment logging for the cipher ML project.

Design:
  - Single module-level ExperimentLogger instance (logger) used by all runners.
  - Every experiment result flows through log_result(); no result is ever lost.
  - Thread-safe append; safe to call from any experiment function.
  - Generates all required CSV variants on demand.

CSV schema (all files share the same extended schema):
    cipher, model, rounds, output_bits, seed, cross_key,
    bit_accuracy, hamming_distance, mean_accuracy, std_accuracy,
    train_loss, val_loss, epochs_run, elapsed_sec

Comparison CSVs are derived views over the master log:
    model_comparison.csv   — best accuracy per (cipher, rounds, output_bits) across models
    cipher_comparison.csv  — best accuracy per (model, rounds, output_bits) across ciphers
    max_rounds_summary.csv — max learnable round per (cipher, model, output_bits)
"""

import csv
import time
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional


# ── Output directories ─────────────────────────────────────────────────────────

RESULTS_DIR = Path(__file__).parent.parent / "outputs" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Master CSV field order ─────────────────────────────────────────────────────

FULL_FIELDS = [
    "cipher", "model", "rounds", "output_bits", "seed", "cross_key",
    "bit_accuracy", "hamming_distance", "mean_accuracy", "std_accuracy",
    "train_loss", "val_loss", "epochs_run", "elapsed_sec",
]

STOP_THRESHOLD = 0.52


# ── Logger class ───────────────────────────────────────────────────────────────

class ExperimentLogger:
    """
    Centralized, thread-safe experiment result store.

    Usage:
        from utils.logger import logger          # import the singleton

        logger.log_result({
            "cipher":       "GIFT",
            "model":        "MLP",
            "rounds":       1,
            "output_bits":  64,
            "seed":         42,
            "cross_key":    False,
            "bit_accuracy": 0.719,
            "hamming_distance": 18.0,
            ...
        })

        logger.save_cipher_csv("GIFT")
        logger.save_global_csv()
        logger.save_comparison_csvs()
    """

    def __init__(self):
        self._rows: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    # ── Core API ───────────────────────────────────────────────────────────────

    def log_result(self, result: Dict[str, Any]) -> None:
        """
        Append one experiment result to the in-memory store.

        All required fields are filled with sensible defaults if missing,
        so callers only need to supply what they have.
        """
        row = {
            "cipher":           result.get("cipher",         "unknown"),
            "model":            result.get("model",          "unknown"),
            "rounds":           int(result.get("rounds",     0)),
            "output_bits":      int(result.get("output_bits", 64)),
            "seed":             int(result.get("seed",       42)),
            "cross_key":        bool(result.get("cross_key", False)),
            "bit_accuracy":     float(result.get("bit_accuracy",
                                      result.get("mean_accuracy", 0.5))),
            "hamming_distance": float(result.get("hamming_distance",
                                      result.get("hamming", 32.0))),
            "mean_accuracy":    float(result.get("mean_accuracy",
                                      result.get("bit_accuracy", 0.5))),
            "std_accuracy":     float(result.get("std_accuracy",  0.0)),
            "train_loss":       float(result.get("train_loss",    0.0)),
            "val_loss":         float(result.get("val_loss",      0.0)),
            "epochs_run":       int(result.get("epochs_run",      0)),
            "elapsed_sec":      float(result.get("elapsed_sec",   0.0)),
        }
        with self._lock:
            self._rows.append(row)

    def log_results_batch(self, results: List[Dict[str, Any]]) -> None:
        """Log multiple results at once."""
        for r in results:
            self.log_result(r)

    # ── Query helpers ──────────────────────────────────────────────────────────

    def get_rows(
        self,
        cipher: Optional[str]   = None,
        model:  Optional[str]   = None,
        cross_key: Optional[bool] = None,
    ) -> List[Dict]:
        """Return rows filtered by optional cipher / model / cross_key."""
        with self._lock:
            rows = list(self._rows)
        if cipher   is not None:
            rows = [r for r in rows if r["cipher"]    == cipher]
        if model    is not None:
            rows = [r for r in rows if r["model"]     == model]
        if cross_key is not None:
            rows = [r for r in rows if r["cross_key"] == cross_key]
        return rows

    def all_ciphers(self)  -> List[str]:
        with self._lock:
            return sorted({r["cipher"] for r in self._rows})

    def all_models(self)   -> List[str]:
        with self._lock:
            return sorted({r["model"]  for r in self._rows})

    def row_count(self) -> int:
        with self._lock:
            return len(self._rows)

    # ── CSV writers ────────────────────────────────────────────────────────────

    def save_cipher_csv(self, cipher_name: str) -> Path:
        """
        Write outputs/results/{cipher}_full_results.csv with ALL columns.
        Includes every model, round, output_bits, seed, and cross_key value
        that was logged for this cipher.
        """
        rows = self.get_rows(cipher=cipher_name)
        path = RESULTS_DIR / f"{cipher_name}_full_results.csv"
        _write_csv(path, rows, FULL_FIELDS)
        print(f"  [logger] Saved: {path.name}  ({len(rows)} rows)")
        return path

    def save_global_csv(self) -> Path:
        """
        Write outputs/results/all_results_full.csv with every row ever logged.
        """
        with self._lock:
            rows = list(self._rows)
        path = RESULTS_DIR / "all_results_full.csv"
        _write_csv(path, rows, FULL_FIELDS)
        print(f"  [logger] Saved: {path.name}  ({len(rows)} rows)")
        return path

    def save_comparison_csvs(self) -> None:
        """
        Write three derived comparison CSVs:
            model_comparison.csv   — one row per (cipher, rounds, output_bits, cross_key)
                                     with accuracy column per model
            cipher_comparison.csv  — one row per (model, rounds, output_bits, cross_key)
                                     with accuracy column per cipher
            max_rounds_summary.csv — max learnable round per (cipher, model, output_bits)
        """
        with self._lock:
            rows = list(self._rows)

        if not rows:
            print("  [logger] No data logged yet — skipping comparison CSVs.")
            return

        _write_model_comparison(rows)
        _write_cipher_comparison(rows)
        _write_max_rounds_summary(rows)

    def save_all_csvs(self, cipher_name: Optional[str] = None) -> None:
        """
        Convenience: write per-cipher CSV (if cipher_name given), global CSV,
        and all comparison CSVs in one call.
        """
        if cipher_name:
            self.save_cipher_csv(cipher_name)
        self.save_global_csv()
        self.save_comparison_csvs()

    def flush_to_disk(self, cipher_name: Optional[str] = None) -> None:
        """Alias for save_all_csvs — useful for ensuring data is written."""
        self.save_all_csvs(cipher_name=cipher_name)

    def clear(self) -> None:
        """Reset in-memory store (useful between test runs)."""
        with self._lock:
            self._rows.clear()


# ── Derived CSV helpers ────────────────────────────────────────────────────────

def _write_csv(path: Path, rows: List[Dict], fields: List[str]) -> None:
    """Write rows to path; fills missing fields with empty string."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            # Fill any missing fields with empty string
            full_row = {k: row.get(k, "") for k in fields}
            writer.writerow(full_row)


def _write_model_comparison(rows: List[Dict]) -> None:
    """
    model_comparison.csv

    Pivot: for each (cipher, rounds, output_bits, cross_key) group,
    show the mean_accuracy of every model side by side.

    Columns: cipher, rounds, output_bits, cross_key,
             <ModelA>_accuracy, <ModelB>_accuracy, ...
    """
    # Collect all unique model names (excluding RandomBaseline is optional;
    # we include it as a baseline column)
    all_models = sorted({r["model"] for r in rows})

    # Group key
    groups: Dict[tuple, Dict[str, float]] = {}
    for row in rows:
        key = (row["cipher"], row["rounds"], row["output_bits"], row["cross_key"])
        if key not in groups:
            groups[key] = {}
        model = row["model"]
        # If multiple seeds, take mean
        existing = groups[key].get(model)
        if existing is None:
            groups[key][model] = row["mean_accuracy"]
        else:
            groups[key][model] = (existing + row["mean_accuracy"]) / 2

    model_cols = [f"{m}_accuracy" for m in all_models]
    fields = ["cipher", "rounds", "output_bits", "cross_key"] + model_cols

    path = RESULTS_DIR / "model_comparison.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for (cipher, rounds, ob, ck), model_acc in sorted(groups.items()):
            row_out = {
                "cipher": cipher, "rounds": rounds,
                "output_bits": ob, "cross_key": ck,
            }
            for m, col in zip(all_models, model_cols):
                row_out[col] = round(model_acc.get(m, float("nan")), 6)
            writer.writerow(row_out)
    print(f"  [logger] Saved: model_comparison.csv  ({len(groups)} groups)")


def _write_cipher_comparison(rows: List[Dict]) -> None:
    """
    cipher_comparison.csv

    Pivot: for each (model, rounds, output_bits, cross_key) group,
    show the mean_accuracy of every cipher side by side.

    Columns: model, rounds, output_bits, cross_key,
             <CipherA>_accuracy, <CipherB>_accuracy, ...
    """
    all_ciphers = sorted({r["cipher"] for r in rows})

    groups: Dict[tuple, Dict[str, float]] = {}
    for row in rows:
        key = (row["model"], row["rounds"], row["output_bits"], row["cross_key"])
        if key not in groups:
            groups[key] = {}
        cipher = row["cipher"]
        existing = groups[key].get(cipher)
        if existing is None:
            groups[key][cipher] = row["mean_accuracy"]
        else:
            groups[key][cipher] = (existing + row["mean_accuracy"]) / 2

    cipher_cols = [f"{c}_accuracy" for c in all_ciphers]
    fields = ["model", "rounds", "output_bits", "cross_key"] + cipher_cols

    path = RESULTS_DIR / "cipher_comparison.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for (model, rounds, ob, ck), cipher_acc in sorted(groups.items()):
            row_out = {
                "model": model, "rounds": rounds,
                "output_bits": ob, "cross_key": ck,
            }
            for c, col in zip(all_ciphers, cipher_cols):
                row_out[col] = round(cipher_acc.get(c, float("nan")), 6)
            writer.writerow(row_out)
    print(f"  [logger] Saved: cipher_comparison.csv  ({len(groups)} groups)")


def _write_max_rounds_summary(rows: List[Dict]) -> None:
    """
    max_rounds_summary.csv

    For each (cipher, model, output_bits, cross_key): the highest round
    for which mean_accuracy > STOP_THRESHOLD.

    Columns: cipher, model, output_bits, cross_key, max_learnable_round
    """
    groups: Dict[tuple, List[tuple]] = {}  # key -> [(rounds, acc)]
    for row in rows:
        key = (row["cipher"], row["model"], row["output_bits"], row["cross_key"])
        groups.setdefault(key, []).append((row["rounds"], row["mean_accuracy"]))

    path = RESULTS_DIR / "max_rounds_summary.csv"
    fields = ["cipher", "model", "output_bits", "cross_key", "max_learnable_round"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for (cipher, model, ob, ck), pairs in sorted(groups.items()):
            best = max((r for r, acc in pairs if acc > STOP_THRESHOLD), default=0)
            writer.writerow({
                "cipher": cipher, "model": model,
                "output_bits": ob, "cross_key": ck,
                "max_learnable_round": best,
            })
    print(f"  [logger] Saved: max_rounds_summary.csv  ({len(groups)} groups)")


# ── Module-level singleton ─────────────────────────────────────────────────────

# All experiment runners import this single instance.
logger = ExperimentLogger()
