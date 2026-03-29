"""
training/sklearn_experiment.py — sklearn experiment runner (no PyTorch needed).

Every result flows through utils.logger.logger:
  - run_sklearn_single() logs one row per call (with seed, cross_key).
  - run_sklearn_auto()   logs per-seed rows + aggregated row per round.
  - run_sklearn_full()   triggers all CSV writes at the end.

Cross-key guarantee: test_key = train_key XOR all-ones when cross_key=True.
CSV is generated in ALL modes including interactive and single-run.
"""

import csv
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

from ciphers import REGISTRY as CIPHER_REGISTRY
from dataset.generator import generate_dataset, train_test_split, VALID_OUTPUT_BITS
from models.sklearn_models import (
    SklearnLogisticRegression, SklearnMLP, RandomBaseline, evaluate_sklearn,
)
from utils.logger import logger                   # ← centralised logger
from utils.metrics import is_learning
from utils.config import (
    STOP_ACCURACY_THRESHOLD, MAX_ROUNDS_TO_TRY, get_round_sequence,
)
from utils.seed import set_seed

RESULTS_DIR = Path(__file__).parent.parent / "outputs" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SKLEARN_MODELS = {
    "LogisticRegression": SklearnLogisticRegression,
    "MLP":                SklearnMLP,
    "RandomBaseline":     RandomBaseline,
}

# Legacy field set (backward compat with existing plot code)
LEGACY_FIELDS = [
    "cipher", "model", "rounds", "output_bits",
    "bit_accuracy", "mean_accuracy", "std_accuracy",
    "hamming_distance", "cross_key",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _compute_max_learnable_round(
    rounds: list, accuracies: list,
    threshold: float = STOP_ACCURACY_THRESHOLD,
) -> int:
    return max((r for r, acc in zip(rounds, accuracies) if acc > threshold), default=0)


def _write_legacy_csv(cipher_name: str, rows: list) -> None:
    """Write legacy per-cipher CSV (backward compat with plot code)."""
    path = RESULTS_DIR / f"{cipher_name}_results.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEGACY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  [csv] Saved: {path.name}")


def _append_all_results_csv(rows: list) -> None:
    """Append to legacy all_results.csv."""
    path    = RESULTS_DIR / "all_results.csv"
    existed = path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEGACY_FIELDS, extrasaction="ignore")
        if not existed:
            writer.writeheader()
        writer.writerows(rows)
    print(f"  [csv] Appended to: {path.name}")


def _train_and_eval_once(
    cipher_mod, cipher_name, model_name, rounds,
    train_key, test_key, use_cache, output_bits, seed,
):
    """
    Core single-seed train/eval. Returns metrics dict.
    cross_key is implicitly encoded by train_key != test_key.
    """
    is_cross = (test_key != train_key)

    # Training data
    X_tr, y_tr = generate_dataset(
        cipher_mod, cipher_name, train_key, rounds,
        use_cache=use_cache, output_bits=output_bits, seed=seed,
    )
    X_train, _, y_train, _ = train_test_split(X_tr, y_tr, seed=seed)

    # Test data — different key when cross-key
    if is_cross:
        X_te, y_te = generate_dataset(
            cipher_mod,
            cipher_name + "_ck",  # distinct cache namespace
            test_key, rounds,
            use_cache=False,       # never cache cross-key data
            output_bits=output_bits, seed=seed + 999,
        )
        _, X_test, _, y_test = train_test_split(X_te, y_te, seed=seed)
    else:
        _, X_test, _, y_test = train_test_split(X_tr, y_tr, seed=seed)

    cls   = SKLEARN_MODELS[model_name]
    model = cls(cipher_mod.BLOCK_SIZE, output_bits)

    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0

    metrics = evaluate_sklearn(model, X_test, y_test)
    metrics["elapsed_sec"] = elapsed
    return metrics


# ── Public API ────────────────────────────────────────────────────────────────

def run_sklearn_single(
    cipher_name: str,
    model_name:  str,
    rounds:      int,
    key:         Optional[int] = None,
    use_cache:   bool = True,
    verbose:     bool = True,
    output_bits: int  = 64,
    cross_key:   bool = False,
    n_seeds:     int  = 1,
) -> Dict:
    """
    Train and evaluate one sklearn model for one (cipher, rounds, output_bits).

    Cross-key: test_key = train_key XOR all-ones when cross_key=True.
    Logs one row per seed; also logs aggregated row when n_seeds > 1.
    CSVs are flushed immediately so interactive mode is never empty.
    """
    set_seed(42)
    cipher_mod = CIPHER_REGISTRY[cipher_name]
    train_key  = cipher_mod.DEFAULT_KEY if key is None else key
    # CROSS-KEY FIX: always different key for test when cross_key=True
    test_key   = int(train_key) ^ 0xFFFFFFFFFFFFFFFF if cross_key else train_key

    if verbose:
        tag = " [CROSS-KEY]" if cross_key else ""
        print(f"\n  [sklearn{tag}] cipher={cipher_name}  model={model_name}"
              f"  r={rounds}  out={output_bits}bits")
        if cross_key:
            print(f"    TrainKey=0x{train_key:X}  TestKey=0x{test_key:X}")

    seeds    = list(range(42, 42 + n_seeds))
    all_acc, all_ham = [], []
    last_elapsed = 0.0

    for seed in seeds:
        m = _train_and_eval_once(
            cipher_mod, cipher_name, model_name, rounds,
            train_key, test_key, use_cache, output_bits, seed,
        )
        all_acc.append(m["bit_accuracy"])
        all_ham.append(m["hamming"])
        last_elapsed = m["elapsed_sec"]

        # Log per-seed row immediately
        logger.log_result({
            "cipher":           cipher_name,
            "model":            model_name,
            "rounds":           rounds,
            "output_bits":      output_bits,
            "seed":             seed,
            "cross_key":        cross_key,
            "bit_accuracy":     m["bit_accuracy"],
            "hamming_distance": m["hamming"],
            "mean_accuracy":    m["bit_accuracy"],
            "std_accuracy":     0.0,
            "train_loss":       0.0,
            "val_loss":         0.0,
            "epochs_run":       0,
            "elapsed_sec":      m["elapsed_sec"],
        })

    mean_acc = float(np.mean(all_acc))
    std_acc  = float(np.std(all_acc))
    mean_ham = float(np.mean(all_ham))

    # Log aggregated row when multi-seed
    if n_seeds > 1:
        logger.log_result({
            "cipher":           cipher_name,
            "model":            model_name,
            "rounds":           rounds,
            "output_bits":      output_bits,
            "seed":             -1,          # -1 = aggregated
            "cross_key":        cross_key,
            "bit_accuracy":     mean_acc,
            "hamming_distance": mean_ham,
            "mean_accuracy":    mean_acc,
            "std_accuracy":     std_acc,
            "elapsed_sec":      last_elapsed,
            "train_loss":       0.0,
            "val_loss":         0.0,
            "epochs_run":       0,
        })

    if verbose:
        if n_seeds > 1:
            print(f"    acc={mean_acc:.4f}±{std_acc:.4f}"
                  f"  ham={mean_ham:.2f}/{output_bits}  ({n_seeds} seeds)")
        else:
            print(f"    bit_acc={mean_acc:.4f}"
                  f"  ham={mean_ham:.2f}/{output_bits}"
                  f"  time={last_elapsed:.1f}s")

    # Flush CSVs immediately — ensures interactive mode always produces output
    logger.save_cipher_csv(cipher_name)
    logger.save_global_csv()

    return {
        "cipher":        cipher_name,
        "model":         model_name,
        "rounds":        rounds,
        "output_bits":   output_bits,
        "cross_key":     cross_key,
        "bit_accuracy":  mean_acc,
        "mean_accuracy": mean_acc,
        "std_accuracy":  std_acc,
        "hamming":       mean_ham,
        "elapsed_sec":   last_elapsed,
    }


def run_sklearn_auto(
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
    Logs per-seed rows (via run_sklearn_single) and writes CSVs after sweep.
    """
    rounds_seq = get_round_sequence(max_rounds)
    results    = {
        "rounds": [], "accuracy": [], "hamming": [], "std_accuracy": [],
    }
    no_learn = 0

    for r in rounds_seq:
        res = run_sklearn_single(
            cipher_name, model_name, r, key, use_cache, verbose,
            output_bits, cross_key, n_seeds,
        )
        results["rounds"].append(r)
        results["accuracy"].append(res["bit_accuracy"])
        results["hamming"].append(res["hamming"])
        results["std_accuracy"].append(res["std_accuracy"])

        if not is_learning(res["bit_accuracy"]):
            no_learn += 1
            if verbose:
                print(f"  [STOP] out={output_bits}bits:"
                      f" acc={res['bit_accuracy']:.4f} ≤ 0.52 at r={r}"
                      f" ({no_learn}/2)")
            if no_learn >= 2:
                if verbose:
                    print("  [STOP] Two consecutive no-learn rounds — halting.")
                break
        else:
            no_learn = 0

    results["max_learnable_round"] = _compute_max_learnable_round(
        results["rounds"], results["accuracy"],
    )

    # Write all CSVs after sweep
    logger.save_cipher_csv(cipher_name)
    logger.save_global_csv()
    logger.save_comparison_csvs()

    return results


def run_sklearn_full(
    cipher_name:      str,
    model_names:      List[str] = None,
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
    Automatically includes RandomBaseline.
    Writes all CSVs (per-cipher, global, comparison) and plots.
    """
    if model_names is None:
        model_names = list(SKLEARN_MODELS.keys())
    if output_bits_list is None:
        output_bits_list = [64]

    if "RandomBaseline" not in model_names:
        model_names = list(model_names) + ["RandomBaseline"]

    legacy_rows     = []
    max_rounds_data = {}
    all_ob_results  = {}

    for mname in model_names:
        max_rounds_data[mname] = {}
        all_ob_results[mname]  = {}

        for ob in output_bits_list:
            res = run_sklearn_auto(
                cipher_name, mname, key, use_cache, verbose,
                max_rounds, ob, cross_key, n_seeds,
            )
            all_ob_results[mname][ob] = res
            max_rounds_data[mname][ob] = res["max_learnable_round"]

            for i, r in enumerate(res["rounds"]):
                legacy_rows.append({
                    "cipher":           cipher_name,
                    "model":            mname,
                    "rounds":           r,
                    "output_bits":      ob,
                    "bit_accuracy":     res["accuracy"][i],
                    "mean_accuracy":    res["accuracy"][i],
                    "std_accuracy":     res["std_accuracy"][i],
                    "hamming_distance": res["hamming"][i],
                    "cross_key":        cross_key,
                })

    # ── Legacy CSVs (backward compat) ────────────────────────────────────────
    _write_legacy_csv(cipher_name, legacy_rows)
    _append_all_results_csv(legacy_rows)

    # ── Full logger CSVs ──────────────────────────────────────────────────────
    logger.save_cipher_csv(cipher_name)
    logger.save_global_csv()
    logger.save_comparison_csvs()

    # ── Plots (non-fatal) ─────────────────────────────────────────────────────
    try:
        from utils.plotting import (
            plot_accuracy_vs_rounds, plot_hamming_vs_rounds,
            plot_output_bits_comparison, plot_output_bits_heatmap,
            plot_max_rounds_heatmap, plot_output_bits_vs_max_rounds,
        )
        from ciphers import REGISTRY as CIPHER_REGISTRY

        block_size = CIPHER_REGISTRY[cipher_name].BLOCK_SIZE

        if 64 in output_bits_list:
            acc64 = {
                m: all_ob_results[m][64]
                for m in model_names
                if 64 in all_ob_results.get(m, {})
            }
            if acc64:
                plot_accuracy_vs_rounds(acc64, cipher_name)
                plot_hamming_vs_rounds(acc64, cipher_name, block_size)

        if len(output_bits_list) > 1:
            for mname in model_names:
                if mname == "RandomBaseline":
                    continue
                if mname in all_ob_results:
                    plot_output_bits_comparison(
                        all_ob_results[mname], cipher_name, mname)
                    plot_output_bits_heatmap(
                        all_ob_results[mname], cipher_name, mname)
                    if mname in max_rounds_data:
                        plot_output_bits_vs_max_rounds(
                            max_rounds_data[mname], cipher_name, mname)

        plot_max_rounds_heatmap(max_rounds_data, cipher_name)

    except Exception as exc:
        print(f"  [plot WARNING] {exc}")


def run_sklearn_cross_key(
    cipher_name:      str,
    model_names:      List[str],
    output_bits_list: List[int] = None,
    max_rounds:       int = MAX_ROUNDS_TO_TRY,
    verbose:          bool = True,
) -> None:
    """
    Compare same-key vs cross-key; plot generalisation gap.
    Both sweeps log correct cross_key=False / cross_key=True values.
    """
    from utils.plotting import plot_generalization_gap

    if output_bits_list is None:
        output_bits_list = [64]
    if "RandomBaseline" not in model_names:
        model_names = list(model_names) + ["RandomBaseline"]

    for mname in model_names:
        for ob in output_bits_list:
            if verbose:
                print(f"\n  [cross-key sweep] {cipher_name} | {mname} | {ob}bits")
            same_res  = run_sklearn_auto(
                cipher_name, mname, max_rounds=max_rounds,
                output_bits=ob, cross_key=False, verbose=verbose,
            )
            cross_res = run_sklearn_auto(
                cipher_name, mname, max_rounds=max_rounds,
                output_bits=ob, cross_key=True, verbose=verbose,
            )
            try:
                plot_generalization_gap(same_res, cross_res, cipher_name, mname, ob)
            except Exception as exc:
                print(f"  [plot WARNING] gap: {exc}")

    # Final flush
    logger.save_cipher_csv(cipher_name)
    logger.save_global_csv()
    logger.save_comparison_csvs()
