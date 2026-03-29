# Learning Reduced-Round Cipher Behavior using Machine Learning

> **Can a machine learning model learn to mimic a cipher just by watching its inputs and outputs?**

This project answers that question experimentally. We train ML models to predict ciphertext from plaintext across 7 ciphers and 4 ML architectures, studying exactly when — and why — learning becomes impossible as encryption rounds increase.

---

## What Problem Are We Solving?

Modern block ciphers are designed to look completely random. But what if we reduce their internal rounds? At r=1, is there still learnable structure? At r=2? This project finds the **maximum learnable round** for each cipher and each ML model, building a precise picture of where cryptographic security kicks in.

---

## Quick Concepts

### Bit Accuracy
The fraction of individual ciphertext bits the model predicted correctly.

- `1.0` = perfect prediction (100%)
- `0.5` = random guessing (50%) — this is the failure baseline
- Any value ≤ 0.52 means the model has failed to learn

> **Example:** Predicting `10110100` when the truth is `10110110` → 7/8 bits correct → 87.5% accuracy.

### Hamming Distance
How many bit positions differ between the predicted and true ciphertext.

- `0` = perfect prediction
- `32` (for 64-bit ciphertext) = random guessing
- Lower is better

> **Example:** `10110100` vs `10110110` → 1 bit differs → Hamming distance = 1.

### Dataset
30,000 random (plaintext, ciphertext) pairs for early rounds; 8,000 for later rounds. Split 80/20 for train/test. Key is always fixed during an experiment.

---

## Ciphers

| Cipher | Type | Block | Key | Notes |
|---|---|---|---|---|
| XORCipher | Block | 64-bit | 64-bit | Trivially learnable (C = P XOR K) |
| FeistelToy | Block | 64-bit | 64-bit | Intentionally weak; learnable up to ~8 rounds |
| GIFT-64 | Block | 64-bit | 128-bit | Bit-permutation leaks at r=1 |
| SKINNY-64 | Block | 64-bit | 128-bit | Some S-box linearity at r=1 |
| SPECK 64/128 | Block | 64-bit | 128-bit | ARX design; resists ML from r=1 |
| LED-64 | Block | 64-bit | 64-bit | AES-like; full diffusion immediately |
| Trivium | Stream | 64-bit | 80-bit | Keystream cipher; rounds = init clocks |

---

## ML Models

| Model | Description |
|---|---|
| `LogisticRegression` | Linear baseline; one classifier per output bit |
| `MLP` | 3-layer deep network; main model |
| `CNN` | 1D convolution over bit sequence |
| `MINE` | Mutual information estimator (PyTorch only) |
| `RandomBaseline` | Uniform random prediction; always ~50% |

---

## Installation

```bash
pip install numpy scikit-learn matplotlib
# For CNN/MINE support:
pip install torch
```

---

## Running the Project

### Interactive Menu
```bash
python main.py
```
Follow the 4-step menu: choose cipher → model → output bits → mode.

### Batch Mode (recommended)

```bash
# Auto-sweep a specific cipher + model
python main.py --batch --cipher GIFT --model MLP

# Predict only 8 bits (easier task)
python main.py --batch --cipher GIFT --model MLP --output-bits 8

# Run ALL ciphers, ALL models, ALL output sizes
python main.py --batch --all-ciphers --all-models --all-output-bits --max-rounds 6

# XOR cipher (expect ~100% accuracy)
python main.py --batch --cipher XORCipher --model LogisticRegression

# Trivium stream cipher (use smaller rounds)
python main.py --batch --cipher Trivium --model MLP --max-rounds 200

# Cross-key generalisation experiment
python main.py --batch --cipher GIFT --model MLP --cross-key

# Multi-seed (mean ± std over 3 runs)
python main.py --batch --cipher SKINNY --model ALL --multi-seed 3

# Specific round only
python main.py --batch --cipher SPECK --model MLP --rounds 2 --output-bits 32
```

### All CLI Flags

| Flag | Description |
|---|---|
| `--batch` | Non-interactive mode |
| `--cipher NAME` | Cipher to use (or `ALL`) |
| `--model NAME` | ML model (or `ALL`) |
| `--rounds N` | Run only round N |
| `--max-rounds N` | Maximum round for auto-sweep (default: 12) |
| `--output-bits N` | Predict N bits: 8, 16, 32, 64 (or 0 for all) |
| `--cross-key` | Train on key K1, test on key K2 |
| `--multi-seed N` | Repeat N times; report mean ± std |
| `--all-ciphers` | Override `--cipher` with all ciphers |
| `--all-models` | Override `--model` with all models |
| `--all-output-bits` | Run 64, 32, 16, 8 bits |
| `--no-cache` | Re-generate datasets (don't use disk cache) |

---

## Block vs Stream Cipher

**Block cipher**: Takes a fixed-size block of plaintext (e.g., 64 bits) and transforms it using a key and multiple rounds. Each round applies substitution, permutation, and mixing. (SPECK, GIFT, LED, SKINNY, FeistelToy, XORCipher)

**Stream cipher**: Generates a long keystream from the key and XORs it with the plaintext bit-by-bit. No concept of "rounds" in the traditional sense; instead, the cipher has an *initialisation phase* (our "rounds") that mixes the key into the internal state. (Trivium)

In this project, for Trivium, `rounds = number of initialisation clock cycles`. Fewer init cycles = weaker initialisation = more learnable.

---

## Output Bits Experiment

Instead of predicting all 64 ciphertext bits, we try predicting just the first N bits. Key finding:

- Fewer output bits = higher achievable accuracy = more rounds still learnable
- For FeistelToy with MLP: 64-bit output fails at r=2; 8-bit output stays at 100% through r=8

This has real implications: even when a cipher resists full ciphertext prediction, partial bit leakage may persist for many more rounds.

---

## Cross-Key Experiment

Train on key K1, test on key K2 (K2 = K1 XOR all-ones).

Expected: accuracy drops to ~50% for all real ciphers — confirming the model learned key-specific patterns, not the cipher's structure. Use `--cross-key` to enable.

---

## Outputs

All results are saved automatically:

```
outputs/
├── plots/
│   ├── {CIPHER}_accuracy_vs_rounds.png
│   ├── {CIPHER}_hamming_vs_rounds.png
│   ├── {CIPHER}_max_rounds_heatmap.png
│   ├── {CIPHER}_{MODEL}_accuracy_outputs.png    # multi-output comparison
│   ├── {CIPHER}_{MODEL}_output_heatmap.png
│   └── {CIPHER}_{MODEL}_ob{N}_generalization_gap.png
└── results/
    ├── {CIPHER}_results.csv
    ├── all_results.csv
    └── max_rounds_summary.csv
```

### CSV Columns

`cipher, model, rounds, output_bits, bit_accuracy, mean_accuracy, std_accuracy, hamming_distance, cross_key`

---

## Folder Structure

```
cipher_ml/
├── ciphers/          # Cipher implementations
│   ├── speck.py      # SPECK 64/128
│   ├── led.py        # LED-64
│   ├── gift.py       # GIFT-64
│   ├── skinny.py     # SKINNY-64/128
│   ├── feistel.py    # Toy Feistel (weak by design)
│   ├── trivium.py    # Trivium stream cipher
│   ├── xor_cipher.py # XOR cipher (fully learnable baseline)
│   └── __init__.py   # Cipher registry
├── dataset/
│   └── generator.py  # Dataset generation + caching
├── models/
│   ├── sklearn_models.py   # LogReg, MLP, RandomBaseline (no PyTorch)
│   ├── mlp.py              # PyTorch MLP
│   ├── cnn.py              # PyTorch CNN
│   ├── mine.py             # MINE (mutual information estimator)
│   └── logistic_regression.py
├── training/
│   ├── sklearn_experiment.py  # Main experiment runner
│   ├── experiment.py          # PyTorch experiment runner
│   └── trainer.py             # Training loop + early stopping
├── utils/
│   ├── plotting.py     # All plot functions
│   ├── metrics.py      # Bit accuracy, Hamming distance
│   ├── config.py       # Hyperparameters and constants
│   └── seed.py         # Reproducibility
├── outputs/            # Auto-created; all results go here
├── main.py             # CLI entry point
└── README.md
```

---

## Sample Results

| Cipher | Model | Rounds | Output bits | Accuracy |
|---|---|---|---|---|
| XORCipher | LogReg | 1 | 64 | ~100% |
| FeistelToy | MLP | 1 | 8 | 100% |
| GIFT | MLP | 1 | 64 | 71.9% |
| SKINNY | MLP | 1 | 64 | 62.2% |
| SPECK | MLP | 1 | 64 | 51.6% |
| LED | LogReg | 1 | 64 | 50.0% |
| Trivium | MLP | 10 | 64 | ~51% |

**Key insight**: Real cryptographic ciphers reach ~50% (random) after just 1–2 rounds. The Toy Feistel and XOR cipher demonstrate what "learnable" looks like.
