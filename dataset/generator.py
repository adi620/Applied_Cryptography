"""
Dataset generation utilities — supports partial output prediction.

output_bits controls how many ciphertext bits are used as the target:
    64 = full ciphertext (existing behaviour)
    32 / 16 / 8 = first N bits of the ciphertext (sliced AFTER generation)

The CACHE always stores the full 64-bit ciphertext so a single cached file
works for all output_bits values without re-encryption.

Stream ciphers (Trivium): the same keystream is XORed with each plaintext,
so the dataset still has meaningful diversity — different plaintexts yield
different ciphertexts.
"""

import numpy as np
import hashlib
from pathlib import Path
from typing import Tuple, Optional

CACHE_DIR = Path(__file__).parent.parent / "outputs" / "datasets"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = Path(__file__).parent.parent / "outputs" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

VALID_OUTPUT_BITS = (8, 16, 32, 64)


def get_dataset_size(rounds: int) -> int:
    """Adaptive dataset size: more samples for early rounds."""
    if rounds <= 2:
        return 30_000
    elif rounds <= 4:
        return 15_000
    else:
        return 8_000


def int_to_bits(arr: np.ndarray, n_bits: int) -> np.ndarray:
    """
    Convert array of uint64 to binary matrix, MSB first.
    Returns shape (N, n_bits), float32.
    """
    arr  = arr.astype(np.uint64)
    bits = np.zeros((len(arr), n_bits), dtype=np.float32)
    for i in range(n_bits):
        bits[:, n_bits - 1 - i] = (
            (arr >> np.uint64(i)) & np.uint64(1)
        ).astype(np.float32)
    return bits


def bits_to_int(bits: np.ndarray) -> np.ndarray:
    """Convert binary matrix (N, n_bits) MSB first -> uint64 array."""
    n_bits = bits.shape[1]
    result = np.zeros(len(bits), dtype=np.uint64)
    for i in range(n_bits):
        result += (
            bits[:, n_bits - 1 - i].astype(np.uint64) << np.uint64(i)
        )
    return result


def _cache_path(cipher_name: str, key: int, rounds: int, n_samples: int) -> Path:
    tag = hashlib.md5(
        f"{cipher_name}_{key}_{rounds}_{n_samples}".encode()
    ).hexdigest()[:12]
    return CACHE_DIR / f"{cipher_name}_r{rounds}_{tag}.npz"


def generate_dataset(
    cipher_module,
    cipher_name: str,
    key: int,
    rounds: int,
    n_samples: Optional[int] = None,
    seed: int = 42,
    use_cache: bool = True,
    output_bits: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate (X, y) where:
        X = plaintext bits, shape (N, block_size), float32
        y = first output_bits of ciphertext bits (MSB first),
            shape (N, output_bits), float32

    Args:
        cipher_module : module with encrypt_batch(), BLOCK_SIZE, DEFAULT_KEY
        cipher_name   : string id used for caching
        key           : fixed encryption key
        rounds        : number of cipher rounds / init cycles
        n_samples     : number of samples (auto if None)
        seed          : RNG seed for reproducibility
        use_cache     : load/save full-64-bit cache from disk
        output_bits   : how many ciphertext bits to predict (8/16/32/64)

    Returns:
        X : shape (N, block_size), float32
        y : shape (N, output_bits), float32
    """
    assert output_bits in VALID_OUTPUT_BITS, (
        f"output_bits must be one of {VALID_OUTPUT_BITS}, got {output_bits}"
    )

    if n_samples is None:
        n_samples = get_dataset_size(rounds)

    block_size = cipher_module.BLOCK_SIZE
    cache_fp   = _cache_path(cipher_name, key, rounds, n_samples)

    if use_cache and cache_fp.exists():
        data   = np.load(cache_fp)
        X      = data["X"]
        y_full = data["y"]
        print(f"  [cache] Loaded {cipher_name} r={rounds} n={n_samples} from disk")
    else:
        rng  = np.random.default_rng(seed)
        mask = (
            np.uint64(0xFFFFFFFFFFFFFFFF)
            if block_size >= 64
            else np.uint64((1 << block_size) - 1)
        )
        plaintexts = (
            rng.integers(0, 2**63, size=n_samples, dtype=np.int64)
            .view(np.uint64) & mask
        )

        print(
            f"  [gen] Encrypting {n_samples:,} samples for"
            f" {cipher_name} r={rounds} ...",
            end="",
            flush=True,
        )
        ciphertexts = cipher_module.encrypt_batch(plaintexts, key, rounds)
        print(" done.")

        X      = int_to_bits(plaintexts,  block_size)
        y_full = int_to_bits(ciphertexts, block_size)

        if use_cache:
            np.savez_compressed(cache_fp, X=X, y=y_full)

    # Slice: take first output_bits columns (MSB side)
    y = y_full[:, :output_bits]
    return X, y


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """80/20 train/test split with deterministic shuffle."""
    rng   = np.random.default_rng(seed)
    idx   = rng.permutation(len(X))
    split = int(len(X) * (1 - test_ratio))
    return (
        X[idx[:split]], X[idx[split:]],
        y[idx[:split]], y[idx[split:]],
    )
