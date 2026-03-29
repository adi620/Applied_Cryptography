"""
Toy Feistel Cipher (v2) -- intentionally weak for extended ML learnability.
Block size : 64 bits (L=32 high, R=32 low)
Key        : 64 bits
Goal       : learnable up to 6-8 rounds for small output_bits

Design choices that keep it weak:
  - Round function F is just XOR with round key (no rotation, no S-box)
    => pure linear operation, trivially approximated by logistic regression
  - Key schedule is a simple rotation, so round keys are highly correlated
  - No avalanche effect: each output bit depends on very few input bits
"""

import numpy as np

BLOCK_SIZE  = 64
KEY_SIZE    = 64
MAX_ROUNDS  = 16
DEFAULT_KEY = 0xDEADBEEFCAFEBABE

MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF


def _round_key(key: int, r: int) -> int:
    """Rotate key right by 5*r bits, return lower 32 bits."""
    shift = (5 * r) % 64
    rotated = ((key >> shift) | (key << (64 - shift))) & MASK64
    return rotated & MASK32


def _F(R: int, K: int) -> int:
    """
    Minimal round function: pure XOR.
    No rotation, no substitution => maximum linearity => easiest for ML.
    """
    return (R ^ K) & MASK32


def encrypt_block(plaintext: int, key: int, rounds: int) -> int:
    """Encrypt a 64-bit block using the weak Toy Feistel cipher."""
    L = (plaintext >> 32) & MASK32
    R = plaintext & MASK32
    for r in range(min(rounds, MAX_ROUNDS)):
        K_r  = _round_key(key, r)
        L, R = R, (L ^ _F(R, K_r)) & MASK32
    return ((L & MASK32) << 32) | (R & MASK32)


def encrypt_batch(plaintexts: np.ndarray, key: int, rounds: int) -> np.ndarray:
    """
    Vectorised Feistel encryption over uint64 array.
    Uses pure numpy operations -- no Python loops over samples.
    """
    n_rounds = min(rounds, MAX_ROUNDS)
    pts = plaintexts.astype(np.uint64)
    L   = (pts >> np.uint64(32)).astype(np.uint32)
    R   = (pts & np.uint64(MASK32)).astype(np.uint32)

    for r in range(n_rounds):
        K_r   = np.uint32(_round_key(key, r))
        F_val = (R ^ K_r).astype(np.uint32)          # pure XOR -- maximally linear
        new_R = (L ^ F_val).astype(np.uint32)
        L, R  = R, new_R

    return (L.astype(np.uint64) << np.uint64(32)) | R.astype(np.uint64)


def encrypt(plaintext, key: int, rounds: int):
    """Unified interface: int or ndarray."""
    if isinstance(plaintext, np.ndarray):
        return encrypt_batch(plaintext, key, rounds)
    return encrypt_block(plaintext, key, rounds)


if __name__ == "__main__":
    pt  = 0x0123456789ABCDEF
    key = DEFAULT_KEY
    print("Toy Feistel (v2) self-test:")
    for r in [1, 2, 4, 6, 8]:
        ct = encrypt_block(pt, key, r)
        print("  r={:2d}  CT=0x{:016X}".format(r, ct))
    batch = np.array([pt, pt ^ 1, pt ^ 0xFF], dtype=np.uint64)
    out   = encrypt_batch(batch, key, 4)
    for i, p in enumerate(batch):
        s = encrypt_block(int(p), key, 4)
        assert s == int(out[i]), "Mismatch at {}".format(i)
    print("  Batch/single consistency: PASS")
