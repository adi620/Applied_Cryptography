"""
training/experiment.py — PyTorch experiment runner.

Every result flows through utils.logger.logger so that:
  - run_single()         logs immediately after each eval
  - run_auto()           logs aggregated (mean/std) after each round
  - run_full_experiment()logs via run_auto; writes all CSVs at the end
  - run_cross_key_experiment() logs both same-key and cross-key rows

CSV is written in ALL modes (single, auto, full, cross-key).
Cross-key column is always correctly stored as True/False.
Multi-seed: mean_accuracy and std_accuracy stored per row; per-seed rows
also logged individually so the global CSV contains full granularity.
"""

import csv
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional

from ciphers import REGISTRY as CIPHER_REGISTRY
from models import MODEL_REGISTRY
from dataset.generator import generate_dataset, train_test_split, VALID_OUTPUT_BITS
from training.trainer import Trainer
from utils.config import (
    DEVICE, BATCH_SIZE, MAX_EPOCHS, LR, EARLY_STOP_PATIENCE,
    STOP_ACCURACY_THRESHOLD, MAX_ROUNDS_TO_TRY, get_round_sequence,
)
from utils.logger import logger                   # ← centralised logger
from utils.metrics import is_learning
from utils.plotting import (
    plot_accuracy_vs_rounds, plot_hamming_vs_rounds,
    plot_loss_curve, plot_summary_heatmap,
    plot_output_bits_comparison, plot_output_bits_heatmap,
    plot_max_rounds_heatmap, plot_output_bits_vs_max_rounds,
    plot_generalization_gap,
)
from utils.seed import set_seed

RESULTS_DIR = Path(__file__).parent.parent / "outputs" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEP  = "=" * 60
HASH = "#" * 60


# ── Random Baseline ───────────────────────────────────────────────────────────

def _random_baseline_metrics(X_test, y_test, output_bits):
    """Uniform random predictor — accuracy ≈ 0.50 (sanity-check floor)."""
    rng    = np.random.default_rng(99)
    y_pred = rng.integers(0, 2, size=(len(X_test), output_bits)).astype(np.float32)
    y_true = y_test.astype(np.float32)
    acc    = float(np.mean(y_pred == y_true))
    ham    = float(np.mean(np.sum(y_pred != y_true, axis=1)))
    return {"test_acc": acc, "test_hamming": ham}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _compute_max_learnable_round(
    rounds: list, accuracies: list,
    threshold: float = STOP_ACCURACY_THRESHOLD,
) -> int:
    """Return highest round with accuracy > threshold; 0 if never learnt."""
    return max((r for r, acc in zip(rounds, accuracies) if acc > threshold), default=0)


def build_model(model_name: str, input_bits: int, output_bits: int) -> torch.nn.Module:
    """Instantiate a registered PyTorch model."""
    return MODEL_REGISTRY[model_name](input_bits, output_bits)


def _write_rows_csv(cipher_name: str, rows: list) -> None:
    """
    Write a compact per-cipher CSV (legacy schema) alongside the full logger CSV.
    This ensures backward compatibility with existing plot-reading code.
    """
    legacy_fields = [
        "cipher", "model", "rounds", "output_bits",
        "bit_accuracy", "mean_accuracy", "std_accuracy",
        "hamming_distance", "cross_key",
    ]
    path = RESULTS_DIR / f"{cipher_name}_results.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=legacy_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [csv] Saved: {path.name}")


def _append_all_results_csv(rows: list) -> None:
    """Append rows to the legacy all_results.csv (backward compat)."""
    legacy_fields = [
        "cipher", "model", "rounds", "output_bits",
        "bit_accuracy", "mean_accuracy", "std_accuracy",
        "hamming_distance", "cross_key",
    ]
    path    = RESULTS_DIR / "all_results.csv"
    existed = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=legacy_fields, extrasaction="ignore")
        if not existed:
            writer.writeheader()
        writer.writerows(rows)
    print(f"  [csv] Appended to: {path.name}")


# ── Public API ────────────────────────────────────────────────────────────────

def run_single(
    cipher_name: str,
    model_name:  str,
    rounds:      int,
    key:         Optional[int] = None,
    use_cache:   bool = True,
    verbose:     bool = True,
    output_bits: int  = 64,
    cross_key:   bool = False,
    seed:        int  = 42,
) -> Dict:
    """
    Train and evaluate one (cipher, model, rounds, output_bits, seed, cross_key).

    Cross-key guarantee:
        When cross_key=True, test_key = train_key XOR 0xFFFFFFFFFFFFFFFF.
        Training data uses train_key; test data uses test_key.
        The cross_key column is always correctly stored.

    Logging:
        Every call logs one row via logger.log_result().
        CSV is flushed after each single run so interactive mode
        never loses data even if the user exits early.
    """
    set_seed(seed)
    cipher_mod = CIPHER_REGISTRY[cipher_name]
    train_key  = cipher_mod.DEFAULT_KEY if key is None else key
    # CROSS-KEY FIX: test key is always different when cross_key=True
    test_key   = int(train_key) ^ 0xFFFFFFFFFFFFFFFF if cross_key else train_key

    if verbose:
        tag = " [CROSS-KEY]" if cross_key else ""
        print("\n" + SEP)
        print(f"  Cipher={cipher_name}  Model={model_name}"
              f"  Rounds={rounds}  OutBits={output_bits}  Seed={seed}{tag}")
        print(f"  Device={DEVICE}  TrainKey=0x{train_key:X}")
        if cross_key:
            print(f"  TestKey =0x{test_key:X}  (differs from TrainKey)")
        print(SEP)

    # ── Training data (always uses train_key) ─────────────────────────────────
    X_tr, y_tr = generate_dataset(
        cipher_mod, cipher_name, train_key, rounds,
        use_cache=use_cache, output_bits=output_bits, seed=seed,
    )
    X_train, _, y_train, _ = train_test_split(X_tr, y_tr, seed=seed)

    # ── Test data (uses test_key when cross_key=True) ─────────────────────────
    if cross_key:
        X_te, y_te = generate_dataset(
            cipher_mod,
            cipher_name + "_ck",   # distinct cache key — never collides with same-key cache
            test_key,
            rounds,
            use_cache=False,       # never cache cross-key data
            output_bits=output_bits,
            seed=seed + 999,
        )
        _, X_test, _, y_test = train_test_split(X_te, y_te, seed=seed)
    else:
        _, X_test, _, y_test = train_test_split(X_tr, y_tr, seed=seed)

    # ── RandomBaseline short-circuit ──────────────────────────────────────────
    if model_name == "RandomBaseline":
        rb = _random_baseline_metrics(X_test, y_test, output_bits)
        if verbose:
            print(f"\n  -- RandomBaseline  acc={rb['test_acc']:.4f}"
                  f"  ham={rb['test_hamming']:.2f}")
        result = {
            "cipher":           cipher_name,
            "model":            model_name,
            "rounds":           rounds,
            "output_bits":      output_bits,
            "seed":             seed,
            "cross_key":        cross_key,
            "bit_accuracy":     rb["test_acc"],
            "hamming_distance": rb["test_hamming"],
            "mean_accuracy":    rb["test_acc"],
            "std_accuracy":     0.0,
            "train_loss":       0.0,
            "val_loss":         0.0,
            "epochs_run":       0,
            "elapsed_sec":      0.0,
            "hamming":          rb["test_hamming"],   # compat alias
            "train_losses":     [],
            "val_losses":       [],
        }
        logger.log_result(result)
        # Flush CSVs immediately so interactive mode is never empty
        logger.save_cipher_csv(cipher_name)
        logger.save_global_csv()
        return result

    # ── Train ────────────────────────────────────────────────────────────────
    model   = build_model(model_name, cipher_mod.BLOCK_SIZE, output_bits)
    trainer = Trainer(
        model, lr=LR, batch_size=BATCH_SIZE,
        max_epochs=MAX_EPOCHS, patience=EARLY_STOP_PATIENCE, device=DEVICE,
    )

    train_result = trainer.train(X_train, y_train, X_test, y_test, verbose=verbose)
    eval_result  = trainer.evaluate(X_test, y_test)

    t_loss = train_result["train_losses"][-1] if train_result["train_losses"] else 0.0
    v_loss = train_result["val_losses"][-1]   if train_result["val_losses"]   else 0.0

    result = {
        "cipher":           cipher_name,
        "model":            model_name,
        "rounds":           rounds,
        "output_bits":      output_bits,
        "seed":             seed,
        "cross_key":        cross_key,
        "bit_accuracy":     eval_result["test_acc"],
        "hamming_distance": eval_result["test_hamming"],
        "mean_accuracy":    eval_result["test_acc"],
        "std_accuracy":     0.0,
        "train_loss":       t_loss,
        "val_loss":         v_loss,
        "epochs_run":       train_result["epochs_run"],
        "elapsed_sec":      train_result["elapsed_sec"],
        # Compat aliases used by run_auto
        "hamming":          eval_result["test_hamming"],
        "train_losses":     train_result["train_losses"],
        "val_losses":       train_result["val_losses"],
    }

    if verbose:
        print(f"\n  -- Results --")
        print(f"  Bit Accuracy : {result['bit_accuracy']:.4f}  ({output_bits} bits)")
        print(f"  Hamming Dist : {result['hamming_distance']:.2f} / {output_bits}")
        print(f"  Time         : {result['elapsed_sec']:.1f}s")

    # ── Log immediately ───────────────────────────────────────────────────────
    logger.log_result(result)

    # Flush CSVs so interactive / single runs always produce output
    logger.save_cipher_csv(cipher_name)
    logger.save_global_csv()

    # Loss curve plot (non-fatal)
    try:
        plot_loss_curve(
            train_result["train_losses"], train_result["val_losses"],
            cipher_name, model_name, rounds, output_bits,
        )
    except Exception as exc:
        print(f"  [plot WARNING] loss curve: {exc}")

    return result


def run_auto(
    cipher_name: str,
    model_name:  str,
    key:         Optional[int] = None,
    use_cache:   bool = True,
    verbose:     bool = True,
    max_rounds:  int  = MAX_ROUNDS_TO_TRY,
    output_bits: int  = 64,
    cross_key:   bool = False,
    n_seeds:     int  = 1,
) -> Dict:
    """
    Auto-sweep r=1 upward; stop when accuracy ≤ 0.52 for 2 consecutive rounds.

    Multi-seed:
        Runs n_seeds experiments per round (seeds 42, 43, ..., 42+n_seeds-1).
        Logs individual per-seed rows AND an aggregated row (mean/std).

    Logging:
        Logs one row per (round, seed) via logger.log_result().
        Also logs a summary row per round with mean_accuracy and std_accuracy.
        CSVs are written after the sweep completes.
    """
    rounds_seq  = get_round_sequence(max_rounds)
    all_results = {
        "rounds": [], "accuracy": [], "hamming": [],
        "std_accuracy": [], "loss_curves": [],
    }
    summary  = {}
    no_learn = 0
    seeds    = list(range(42, 42 + n_seeds))

    print("\n" + HASH)
    print(f"  AUTO: {cipher_name} | {model_name} | out={output_bits}bits"
          f" | cross_key={cross_key} | seeds={n_seeds}")
    print(f"  Rounds: {rounds_seq}")
    print(HASH)

    for r in rounds_seq:
        accs, hams, tl_last, vl_last = [], [], [], []

        for seed in seeds:
            res = run_single(
                cipher_name, model_name, r, key, use_cache,
                verbose, output_bits, cross_key, seed,
            )
            accs.append(res["bit_accuracy"])
            hams.append(res["hamming_distance"])
            tl_last = res.get("train_losses", [])
            vl_last = res.get("val_losses",   [])
            # Per-seed row already logged inside run_single

        mean_acc = float(np.mean(accs))
        std_acc  = float(np.std(accs))
        mean_ham = float(np.mean(hams))

        # ── Log aggregated row (n_seeds > 1 adds useful mean/std) ─────────────
        if n_seeds > 1:
            logger.log_result({
                "cipher":           cipher_name,
                "model":            model_name,
                "rounds":           r,
                "output_bits":      output_bits,
                "seed":             -1,          # -1 signals "aggregated"
                "cross_key":        cross_key,
                "bit_accuracy":     mean_acc,
                "hamming_distance": mean_ham,
                "mean_accuracy":    mean_acc,
                "std_accuracy":     std_acc,
                "train_loss":       0.0,
                "val_loss":         0.0,
                "epochs_run":       0,
                "elapsed_sec":      0.0,
            })

        all_results["rounds"].append(r)
        all_results["accuracy"].append(mean_acc)
        all_results["hamming"].append(mean_ham)
        all_results["std_accuracy"].append(std_acc)
        all_results["loss_curves"].append((tl_last, vl_last))
        summary[r] = mean_acc

        if verbose and n_seeds > 1:
            print(f"  r={r}  acc={mean_acc:.4f}±{std_acc:.4f}  ham={mean_ham:.2f}")

        if not is_learning(mean_acc):
            no_learn += 1
            if verbose:
                print(f"  [STOP] acc={mean_acc:.4f} ≤ 0.52 at r={r} ({no_learn}/2)")
            if no_learn >= 2:
                if verbose:
                    print("  [STOP] Two consecutive no-learn rounds — halting.")
                break
        else:
            no_learn = 0

    all_results["max_learnable_round"] = _compute_max_learnable_round(
        all_results["rounds"], all_results["accuracy"],
    )

    # ── Write CSVs after sweep completes ──────────────────────────────────────
    logger.save_cipher_csv(cipher_name)
    logger.save_global_csv()
    logger.save_comparison_csvs()

    return {"results": all_results, "summary": summary}


def run_full_experiment(
    cipher_name:      str,
    model_names:      List[str],
    key:              Optional[int] = None,
    use_cache:        bool = True,
    verbose:          bool = True,
    max_rounds:       int  = MAX_ROUNDS_TO_TRY,
    output_bits_list: List[int] = None,
    cross_key:        bool = False,
    n_seeds:          int  = 1,
) -> None:
    """
    Full experiment: all models × all output_bits.

    Always:
      - Includes RandomBaseline automatically.
      - Writes per-cipher CSV, global CSV, and all comparison CSVs.
      - Generates all plots.
      - Logging happens inside run_auto → run_single for every row.
    """
    if output_bits_list is None:
        output_bits_list = [64]

    if "RandomBaseline" not in model_names:
        model_names = list(model_names) + ["RandomBaseline"]

    all_data        = {}
    max_rounds_data = {}
    legacy_rows     = []   # for backward-compat legacy CSV

    for mname in model_names:
        all_data[mname]        = {}
        max_rounds_data[mname] = {}
        for ob in output_bits_list:
            ret = run_auto(
                cipher_name, mname, key, use_cache, verbose,
                max_rounds, ob, cross_key, n_seeds,
            )
            all_data[mname][ob]        = ret["results"]
            max_rounds_data[mname][ob] = ret["results"]["max_learnable_round"]

            for i, r in enumerate(ret["results"]["rounds"]):
                legacy_rows.append({
                    "cipher":           cipher_name,
                    "model":            mname,
                    "rounds":           r,
                    "output_bits":      ob,
                    "bit_accuracy":     ret["results"]["accuracy"][i],
                    "mean_accuracy":    ret["results"]["accuracy"][i],
                    "std_accuracy":     ret["results"]["std_accuracy"][i],
                    "hamming_distance": ret["results"]["hamming"][i],
                    "cross_key":        cross_key,
                })

    # ── Legacy CSVs (backward compat) ────────────────────────────────────────
    _write_rows_csv(cipher_name, legacy_rows)
    _append_all_results_csv(legacy_rows)

    # ── Full logger CSVs ──────────────────────────────────────────────────────
    logger.save_cipher_csv(cipher_name)
    logger.save_global_csv()
    logger.save_comparison_csvs()

    # ── Plots (non-fatal) ─────────────────────────────────────────────────────
    try:
        block_size = CIPHER_REGISTRY[cipher_name].BLOCK_SIZE

        if 64 in output_bits_list:
            acc64 = {m: all_data[m][64] for m in model_names if 64 in all_data[m]}
            if acc64:
                plot_accuracy_vs_rounds(acc64, cipher_name)
                plot_hamming_vs_rounds(acc64, cipher_name, block_size)
            summary_by_model = {
                m: {r: all_data[m][64]["accuracy"][i]
                    for i, r in enumerate(all_data[m][64]["rounds"])}
                for m in model_names if 64 in all_data[m]
            }
            plot_summary_heatmap(summary_by_model, cipher_name)

        if len(output_bits_list) > 1:
            for mname in model_names:
                if mname == "RandomBaseline":
                    continue
                plot_output_bits_comparison(all_data[mname], cipher_name, mname)
                plot_output_bits_heatmap(all_data[mname], cipher_name, mname)
                plot_output_bits_vs_max_rounds(
                    max_rounds_data[mname], cipher_name, mname)

        plot_max_rounds_heatmap(max_rounds_data, cipher_name)

    except Exception as exc:
        print(f"  [plot WARNING] {exc}")


def run_cross_key_experiment(
    cipher_name:      str,
    model_names:      List[str],
    output_bits_list: List[int] = None,
    max_rounds:       int = MAX_ROUNDS_TO_TRY,
    verbose:          bool = True,
) -> None:
    """
    Compare same-key vs cross-key accuracy; plot the generalisation gap.

    Both same-key and cross-key rows are logged with the correct
    cross_key=False / cross_key=True column value.
    """
    if output_bits_list is None:
        output_bits_list = [64]
    if "RandomBaseline" not in model_names:
        model_names = list(model_names) + ["RandomBaseline"]

    for mname in model_names:
        for ob in output_bits_list:
            if verbose:
                print(f"\n  [cross-key] {cipher_name} | {mname} | {ob}bits")

            # Same-key sweep (cross_key=False → stored correctly)
            same  = run_auto(
                cipher_name, mname, max_rounds=max_rounds,
                output_bits=ob, cross_key=False, verbose=verbose,
            )
            # Cross-key sweep (cross_key=True → stored correctly)
            cross = run_auto(
                cipher_name, mname, max_rounds=max_rounds,
                output_bits=ob, cross_key=True, verbose=verbose,
            )
            try:
                plot_generalization_gap(
                    same["results"], cross["results"], cipher_name, mname, ob)
            except Exception as exc:
                print(f"  [plot WARNING] gap plot: {exc}")

    # Final flush after all cross-key runs
    logger.save_cipher_csv(cipher_name)
    logger.save_global_csv()
    logger.save_comparison_csvs()
