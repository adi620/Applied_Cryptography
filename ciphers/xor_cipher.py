"""
XOR Cipher — trivially learnable cipher for baseline demonstration.

C = P XOR K  (applied blockwise)

Purpose:
  - Show what a fully learnable cipher looks like (should give ~100% accuracy)
  - Provides upper bound on learnability for all experiments
  - Logistic Regression should achieve ~100% since the mapping is perfectly linear
"""

import numpy as np
from typing import Union

BLOCK_SIZE  = 64
KEY_SIZE    = 64
MAX_ROUNDS  = 32       # rounds are no-ops; XOR is the same at any depth
DEFAULT_KEY = 0xDEADBEEFCAFEBABE


def encrypt_block(plaintext: int, key: int, rounds: int) -> int:
    """XOR cipher: C = P XOR K. Rounds are ignored (XOR is its own inverse)."""
    return (plaintext ^ (key & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF


def encrypt_batch(plaintexts: np.ndarray, key: int, rounds: int) -> np.ndarray:
    """
    Vectorised XOR encryption.
    Args:
        plaintexts: np.ndarray dtype uint64, shape (N,)
        key       : 64-bit integer
        rounds    : ignored
    Returns:
        np.ndarray dtype uint64, shape (N,)
    """
    k = np.uint64(key & 0xFFFFFFFFFFFFFFFF)
    return (plaintexts.astype(np.uint64) ^ k).astype(np.uint64)


def encrypt(plaintext: Union[int, np.ndarray], key: int, rounds: int):
    """Unified interface: int or ndarray."""
    if isinstance(plaintext, np.ndarray):
        return encrypt_batch(plaintext, key, rounds)
    return encrypt_block(plaintext, key, rounds)


if __name__ == "__main__":
    pt  = 0x0123456789ABCDEF
    key = DEFAULT_KEY
    ct  = encrypt_block(pt, key, 1)
    dec = encrypt_block(ct, key, 1)   # XOR is self-inverse
    print("XOR Cipher self-test:")
    print("  PT  = 0x{:016X}".format(pt))
    print("  CT  = 0x{:016X}".format(ct))
    print("  DEC = 0x{:016X}  (should equal PT)".format(dec))
    assert dec == pt, "Decryption failed"
    batch = np.array([pt, pt ^ 1, pt ^ 0xFF], dtype=np.uint64)
    out   = encrypt_batch(batch, key, 1)
    for i, p in enumerate(batch):
        s = encrypt_block(int(p), key, 1)
        assert s == int(out[i]), "Mismatch at {}".format(i)
    print("  Batch/single consistency: PASS")
    print("  Expected ML bit accuracy: ~100% (linear function)")
