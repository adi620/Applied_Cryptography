"""
SPECK 64/128 Lightweight Block Cipher Implementation
Block size: 64 bits | Key size: 128 bits | Max rounds: 27

Reference: Beaulieu et al., "The SIMON and SPECK Families of Lightweight Block Ciphers", 2013
"""

import numpy as np
from typing import Union

WORD_SIZE  = 32
ALPHA      = 8
BETA       = 3
KEY_WORDS  = 4
MAX_ROUNDS = 27
MASK32     = 0xFFFFFFFF
BLOCK_SIZE  = 64
KEY_SIZE    = 128
DEFAULT_KEY = 0x1F1E1D1C1B1A19181716151413121110


def _ror32(x, r):
    return ((x >> r) | (x << (WORD_SIZE - r))) & MASK32

def _rol32(x, r):
    return ((x << r) | (x >> (WORD_SIZE - r))) & MASK32

def _speck_round(x, y, k):
    x = (_ror32(x, ALPHA) + y) & MASK32
    x ^= k
    y = _rol32(y, BETA) ^ x
    return x, y

def _key_schedule(key, rounds):
    words = [(key >> (32 * i)) & MASK32 for i in range(4)]
    k = words[0]
    l = [words[1], words[2], words[3]]
    subkeys = [k]
    for i in range(rounds - 1):
        li_new = (_ror32(l[i % 3], ALPHA) + k) & MASK32
        li_new ^= i
        k = _rol32(k, BETA) ^ li_new
        l[i % 3] = li_new
        subkeys.append(k)
    return subkeys

def encrypt_block(plaintext, key, rounds):
    """Encrypt a single 64-bit plaintext using SPECK 64/128."""
    x = (plaintext >> WORD_SIZE) & MASK32
    y = plaintext & MASK32
    for k in _key_schedule(key, min(rounds, MAX_ROUNDS)):
        x, y = _speck_round(x, y, k)
    return ((x & MASK32) << WORD_SIZE) | (y & MASK32)

def encrypt_batch(plaintexts, key, rounds):
    """
    Vectorised SPECK-64/128 encryption.
    Args:
        plaintexts: np.ndarray dtype uint64, shape (N,)
        key: 128-bit integer
        rounds: number of rounds
    Returns:
        np.ndarray dtype uint64, shape (N,)
    """
    subkeys = _key_schedule(key, min(rounds, MAX_ROUNDS))
    pts = plaintexts.astype(np.uint64)
    x = (pts >> np.uint64(32)).astype(np.uint32)
    y = (pts & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    for k in subkeys:
        k32 = np.uint32(k & MASK32)
        xr = (np.right_shift(x, np.uint32(ALPHA)) |
              np.left_shift(x, np.uint32(WORD_SIZE - ALPHA))).astype(np.uint32)
        x  = (xr.astype(np.uint64) + y.astype(np.uint64)).astype(np.uint32)
        x  = (x ^ k32).astype(np.uint32)
        y  = (np.left_shift(y, np.uint32(BETA)) |
              np.right_shift(y, np.uint32(WORD_SIZE - BETA))).astype(np.uint32)
        y  = (y ^ x).astype(np.uint32)
    return (x.astype(np.uint64) << np.uint64(32)) | y.astype(np.uint64)

def encrypt(plaintext, key, rounds):
    """Unified encrypt interface (single int or batch ndarray)."""
    if isinstance(plaintext, np.ndarray):
        return encrypt_batch(plaintext, key, rounds)
    return encrypt_block(plaintext, key, rounds)

if __name__ == "__main__":
    pt  = 0x6574694C74657374
    key = DEFAULT_KEY
    ct1 = encrypt_block(pt, key, 1)
    ct4 = encrypt_block(pt, key, 4)
    print(f"SPECK 64/128 self-test:")
    print(f"  PT  = {pt:016X}")
    print(f"  CT1 = {ct1:016X}")
    print(f"  CT4 = {ct4:016X}")
    batch = np.array([pt, pt ^ 1, pt ^ 0xFF], dtype=np.uint64)
    out   = encrypt_batch(batch, key, 4)
    for i, p in enumerate(batch):
        s = encrypt_block(int(p), key, 4)
        assert s == int(out[i]), f"Mismatch at {i}"
    print("  Batch/single consistency: PASS")
