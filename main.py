#!/usr/bin/env python3
"""
========================================================
  Learning Reduced-Round Cipher Behavior using ML (v4)
  Interactive CLI
========================================================
  Ciphers : LED | GIFT | SPECK | SKINNY | FeistelToy
            Trivium | XORCipher
  Models  : LogReg | MLP | CNN | MINE | RandomBaseline
  Flags   : --cross-key  --multi-seed N
            --all-ciphers  --all-models  --all-output-bits
========================================================
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import sklearn
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from ciphers import REGISTRY as CIPHER_REGISTRY
from utils.config import MAX_ROUNDS_TO_TRY
from utils.seed import set_seed

CIPHERS             = list(CIPHER_REGISTRY.keys())
PYTORCH_MODELS      = ["LogisticRegression", "MLP", "CNN", "MINE", "RandomBaseline"]
SKLEARN_MODELS      = ["LogisticRegression", "MLP", "RandomBaseline"]
OUTPUT_BITS_OPTIONS = [64, 32, 16, 8]

SEP  = "-" * 52
STAR = "*" * 60
EQ   = "=" * 60

BANNER = """
+============================================================+
|  Learning Reduced-Round Cipher Behavior using ML   (v4)    |
|  Course Project -- ML-2                                    |
+------------------------------------------------------------+
|  Ciphers : LED | GIFT | SPECK | SKINNY | FeistelToy        |
|            Trivium | XORCipher                             |
|  Models  : LogReg | MLP | CNN | MINE | RandomBaseline      |
|  Output  : 64 | 32 | 16 | 8 bits (partial prediction)     |
|  Flags   : --cross-key   --multi-seed N                    |
|            --all-ciphers --all-models --all-output-bits    |
+============================================================+
"""


# ── CLI helpers ────────────────────────────────────────────────────────────────

def print_menu(title, options, extra=None):
    print("\n" + SEP)
    print("  " + title)
    print(SEP)
    for i, opt in enumerate(options, 1):
        print("  [{}] {}".format(i, opt))
    if extra:
        for label, key in extra:
            print("  [{}] {}".format(key, label))
    print(SEP)


def get_choice(prompt, valid):
    valid_upper = [str(v).upper() for v in valid]
    while True:
        val = input(prompt).strip().upper()
        if val in valid_upper:
            return val
        print("  Invalid. Choose from: {}".format(valid))


def select_cipher():
    print_menu("Step 1 -- Select Cipher", CIPHERS, [("Run ALL ciphers", "A")])
    choice = get_choice("  Your choice: ", list(range(1, len(CIPHERS) + 1)) + ["A"])
    return "ALL" if choice == "A" else CIPHERS[int(choice) - 1]


def select_model(available_models):
    print_menu("Step 2 -- Select ML Model", available_models, [("Run ALL models", "A")])
    choice = get_choice(
        "  Your choice: ", list(range(1, len(available_models) + 1)) + ["A"]
    )
    return "ALL" if choice == "A" else available_models[int(choice) - 1]


def select_output_bits():
    labels  = ["{} bits".format(ob) for ob in OUTPUT_BITS_OPTIONS]
    print_menu(
        "Step 3 -- Select Output Bits to Predict",
        labels, [("Run ALL output sizes", "A")],
    )
    choices = list(range(1, len(OUTPUT_BITS_OPTIONS) + 1)) + ["A"]
    choice  = get_choice("  Your choice: ", choices)
    if choice == "A":
        return OUTPUT_BITS_OPTIONS[:]
    return [OUTPUT_BITS_OPTIONS[int(choice) - 1]]


def select_mode():
    print_menu("Step 4 -- Select Run Mode", [
        "Run specific round (enter r manually)",
        "Auto mode: r=1 upward until ML fails",
    ])
    choice = get_choice("  Your choice: ", [1, 2])
    if choice == "1":
        r = int(input("  Enter number of rounds r: ").strip())
        return "specific", r
    return "auto", None


def confirm(cipher, model, ob_list, mode, rounds, cross_key, n_seeds):
    ob_str = ", ".join(str(o) for o in ob_list)
    print("")
    print("  +----- Run Summary ----------------------------+")
    print("  | Cipher      : {:<30}|".format(cipher))
    print("  | Model       : {:<30}|".format(model))
    print("  | Output bits : {:<30}|".format(ob_str))
    print("  | Mode        : {:<30}|".format(mode))
    if rounds:
        print("  | Rounds      : {:<30}|".format(str(rounds)))
    print("  | Cross-key   : {:<30}|".format(str(cross_key)))
    print("  | Seeds       : {:<30}|".format(str(n_seeds)))
    print("  +---------------------------------------------+")
    return input("  Proceed? [Y/n]: ").strip().lower() in ("", "y", "yes")


def _get_backend():
    if TORCH_AVAILABLE:
        return "pytorch"
    elif SKLEARN_AVAILABLE:
        print("\n  [INFO] PyTorch not found -- using scikit-learn backend.")
        print("         CNN and MINE unavailable in sklearn mode.")
        return "sklearn"
    else:
        print("\n  [ERROR] Neither PyTorch nor scikit-learn is available.")
        sys.exit(1)


# ── Dispatch helpers ───────────────────────────────────────────────────────────

def _dispatch_sklearn(
    cipher_name, models, ob_list, mode, rounds,
    use_cache=True, max_rounds=MAX_ROUNDS_TO_TRY,
    cross_key=False, n_seeds=1,
):
    from training.sklearn_experiment import (
        run_sklearn_single, run_sklearn_auto, run_sklearn_full,
        run_sklearn_cross_key,
    )

    if mode == "specific":
        for m in models:
            for ob in ob_list:
                run_sklearn_single(
                    cipher_name, m, rounds,
                    use_cache=use_cache, output_bits=ob,
                    cross_key=cross_key, n_seeds=n_seeds,
                )
    elif cross_key and mode != "specific":
        run_sklearn_cross_key(cipher_name, models, ob_list, max_rounds)
    elif len(models) == 1 and len(ob_list) == 1:
        run_sklearn_auto(
            cipher_name, models[0],
            use_cache=use_cache, max_rounds=max_rounds,
            output_bits=ob_list[0], n_seeds=n_seeds,
        )
    else:
        run_sklearn_full(
            cipher_name, models,
            use_cache=use_cache, max_rounds=max_rounds,
            output_bits_list=ob_list,
            cross_key=cross_key, n_seeds=n_seeds,
        )


def _dispatch_pytorch(
    cipher_name, models, ob_list, mode, rounds,
    use_cache=True, max_rounds=MAX_ROUNDS_TO_TRY,
    cross_key=False, n_seeds=1,
):
    from training.experiment import (
        run_single, run_auto, run_full_experiment, run_cross_key_experiment,
    )

    if mode == "specific":
        for m in models:
            for ob in ob_list:
                run_single(
                    cipher_name, m, rounds,
                    use_cache=use_cache, output_bits=ob,
                    cross_key=cross_key,
                )
    elif cross_key and mode != "specific":
        run_cross_key_experiment(cipher_name, models, ob_list, max_rounds)
    elif len(models) == 1 and len(ob_list) == 1:
        run_auto(
            cipher_name, models[0],
            use_cache=use_cache, max_rounds=max_rounds,
            output_bits=ob_list[0], cross_key=cross_key, n_seeds=n_seeds,
        )
    else:
        run_full_experiment(
            cipher_name, models,
            use_cache=use_cache, max_rounds=max_rounds,
            output_bits_list=ob_list,
            cross_key=cross_key, n_seeds=n_seeds,
        )


# ── Interactive main ───────────────────────────────────────────────────────────

def main():
    print(BANNER)
    backend      = _get_backend()
    avail_models = PYTORCH_MODELS if backend == "pytorch" else SKLEARN_MODELS

    print("\n  Backend  : {}".format(
        "PyTorch" if backend == "pytorch" else "scikit-learn"))
    if backend == "pytorch":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("  Device   : {}".format(device))
    else:
        print("  Device   : CPU")

    set_seed(42)

    while True:
        try:
            cipher_choice = select_cipher()
            model_choice  = select_model(avail_models)
            ob_list       = select_output_bits()
            mode, rounds  = select_mode()

            cross_key   = input(
                "\n  Enable cross-key evaluation? [y/N]: "
            ).strip().lower() in ("y", "yes")
            n_seeds_raw = input(
                "  Multi-seed count (1=fast, e.g. 3 for mean/std): "
            ).strip()
            n_seeds = int(n_seeds_raw) if n_seeds_raw.isdigit() else 1

            ciphers = CIPHERS      if cipher_choice == "ALL" else [cipher_choice]
            models  = avail_models if model_choice  == "ALL" else [model_choice]

            if not confirm(
                cipher_choice, model_choice, ob_list, mode, rounds, cross_key, n_seeds
            ):
                print("  Cancelled.\n")
                continue

            for cipher_name in ciphers:
                print("\n" + STAR)
                print("  Cipher: {}".format(cipher_name))
                print(STAR)
                if backend == "pytorch":
                    _dispatch_pytorch(
                        cipher_name, models, ob_list, mode, rounds,
                        cross_key=cross_key, n_seeds=n_seeds,
                    )
                else:
                    _dispatch_sklearn(
                        cipher_name, models, ob_list, mode, rounds,
                        cross_key=cross_key, n_seeds=n_seeds,
                    )

            print("\n" + EQ)
            print("  Experiment complete!")
            print("  Results -> outputs/results/")
            print("  Plots   -> outputs/plots/")
            print(EQ)

        except KeyboardInterrupt:
            print("\n\n  [Ctrl+C] Goodbye!")
            sys.exit(0)
        except Exception as e:
            import traceback
            print("\n  [ERROR] {}".format(e))
            traceback.print_exc()

        ans = input("\n  Run another experiment? [Y/n]: ").strip().lower()
        if ans not in ("", "y", "yes"):
            print("  Goodbye!")
            break


# ── Batch mode ─────────────────────────────────────────────────────────────────

def _batch(args):
    backend  = _get_backend()
    set_seed(42)

    # --all-ciphers overrides --cipher
    if getattr(args, "all_ciphers", False):
        ciphers = CIPHERS
    else:
        ciphers = CIPHERS if args.cipher == "ALL" else [args.cipher]

    avail = PYTORCH_MODELS if backend == "pytorch" else SKLEARN_MODELS

    # --all-models overrides --model
    if getattr(args, "all_models", False):
        models = avail
    else:
        models = avail if args.model == "ALL" else [args.model]

    # --all-output-bits overrides --output-bits
    if getattr(args, "all_output_bits", False):
        ob_list = OUTPUT_BITS_OPTIONS
    else:
        ob_list = OUTPUT_BITS_OPTIONS if args.output_bits == 0 else [args.output_bits]

    dispatch = _dispatch_pytorch if backend == "pytorch" else _dispatch_sklearn

    for cipher_name in ciphers:
        print("\n" + STAR)
        print("  Cipher: {}".format(cipher_name))
        print(STAR)
        mode   = "specific" if args.rounds else "auto"
        rounds = args.rounds
        dispatch(
            cipher_name, models, ob_list, mode, rounds,
            use_cache=not args.no_cache,
            max_rounds=args.max_rounds,
            cross_key=args.cross_key,
            n_seeds=args.multi_seed,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Cipher Learnability ML Experiments (v4)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                         # interactive menu
  python main.py --batch --cipher SPECK --model MLP
  python main.py --batch --cipher GIFT  --model MLP --output-bits 8
  python main.py --batch --cipher ALL   --model ALL --output-bits 0
  python main.py --batch --cipher FeistelToy --model MLP --max-rounds 10
  python main.py --batch --cipher Trivium    --model MLP --max-rounds 200
  python main.py --batch --cipher XORCipher  --model LogisticRegression
  python main.py --batch --cipher SPECK      --model MLP --cross-key
  python main.py --batch --cipher GIFT       --model ALL --output-bits 0 --multi-seed 3
  python main.py --batch --all-ciphers --all-models --all-output-bits --max-rounds 6
        """
    )
    parser.add_argument("--batch",          action="store_true",
                        help="Non-interactive batch mode")
    parser.add_argument("--cipher",         default="SPECK",
                        choices=CIPHERS + ["ALL"])
    parser.add_argument("--model",          default="MLP",
                        choices=PYTORCH_MODELS + ["ALL"])
    parser.add_argument("--rounds",         type=int, default=None)
    parser.add_argument("--max-rounds",     type=int, default=MAX_ROUNDS_TO_TRY)
    parser.add_argument("--output-bits",    type=int, default=64,
                        choices=[0, 8, 16, 32, 64],
                        help="0 = run all four sizes")
    parser.add_argument("--no-cache",       action="store_true")
    parser.add_argument("--cross-key",      action="store_true",
                        help="Train on K1, test on K2 (cross-key generalisation)")
    parser.add_argument("--multi-seed",     type=int, default=1, metavar="N",
                        help="Repeat N times; report mean ± std")
    # New convenience flags (Part 4)
    parser.add_argument("--all-ciphers",    action="store_true",
                        help="Run all registered ciphers")
    parser.add_argument("--all-models",     action="store_true",
                        help="Run all available models")
    parser.add_argument("--all-output-bits", action="store_true",
                        help="Run all output sizes (64,32,16,8)")
    args = parser.parse_args()

    if args.batch:
        _batch(args)
    else:
        main()
