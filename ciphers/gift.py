"""
GIFT-64 Lightweight Block Cipher Implementation
Block size: 64 bits | Key size: 128 bits | Up to 28 rounds

Reference: Banik et al., "GIFT: A Small Present", CHES 2017
"""

import numpy as np
from typing import Union


# ── GIFT-64 S-box ──────────────────────────────────────────────────────────────
SBOX = [0x1, 0xA, 0x4, 0xC, 0x6, 0xF, 0x3, 0x9,
        0x2, 0xD, 0xB, 0x7, 0x5, 0x0, 0x8, 0xE]

SBOX_INV = [SBOX.index(i) for i in range(16)]

# Bit permutation for GIFT-64 (64-bit state)
PERM = [
    0, 17, 34, 51, 48, 1, 18, 35, 32, 49, 2, 19, 16, 33, 50, 3,
    4, 21, 38, 55, 52, 5, 22, 39, 36, 53, 6, 23, 20, 37, 54, 7,
    8, 25, 42, 59, 56, 9, 26, 43, 40, 57, 10, 27, 24, 41, 58, 11,
    12, 29, 46, 63, 60, 13, 30, 47, 44, 61, 14, 31, 28, 45, 62, 15,
]

# Round constants (28 rounds of GIFT-64)
RCONST = [
    0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3E, 0x3D, 0x3B,
    0x37, 0x2F, 0x1E, 0x3C, 0x39, 0x33, 0x27, 0x0E,
    0x1D, 0x3A, 0x35, 0x2B, 0x16, 0x2C, 0x18, 0x30,
    0x21, 0x02, 0x05, 0x0B,
]


# ── Precompute permutation ─────────────────────────────────────────────────────

def _apply_perm(state: int) -> int:
    """Apply the 64-bit bit permutation to the state."""
    result = 0
    for i in range(64):
        bit = (state >> i) & 1
        result |= bit << PERM[i]
    return result


# ── Key schedule for GIFT-64 with 128-bit key ─────────────────────────────────

def _key_schedule(key: int, rounds: int) -> list:
    """Generate round keys for GIFT-64."""
    # Key is 128 bits stored as Python int
    round_keys = []
    k = key & ((1 << 128) - 1)
    for _ in range(rounds):
        # Extract two 16-bit sub-keys from the 128-bit key
        W0 = k & 0xFFFF
        W1 = (k >> 16) & 0xFFFF
        round_keys.append((W0, W1))
        # Key update: rotate the 128-bit key right by 32 bits
        k = ((k & 0xFFFFFFFF) << 96) | (k >> 32)
        k &= (1 << 128) - 1
    return round_keys


# ── GIFT-64 round function ─────────────────────────────────────────────────────

def encrypt_block(plaintext: int, key: int, rounds: int) -> int:
    """
    Encrypt a single 64-bit plaintext with a 128-bit key for `rounds` rounds.
    """
    state = plaintext & 0xFFFFFFFFFFFFFFFF
    round_keys = _key_schedule(key, rounds)

    for r in range(rounds):
        # SubCells: apply S-box to each 4-bit nibble
        new_state = 0
        for i in range(16):
            nibble = (state >> (4 * i)) & 0xF
            new_state |= SBOX[nibble] << (4 * i)
        state = new_state

        # PermBits: apply bit permutation
        state = _apply_perm(state)

        # AddRoundKey
        W0, W1 = round_keys[r]
        # XOR W0 into bits 0–15, W1 into bits 16–31
        state ^= W0
        state ^= (W1 << 16)

        # AddConstants: XOR round constant into specific bit positions
        rc = RCONST[r % len(RCONST)]
        state ^= (rc & 0x3F)           # bits 0–5
        state ^= (1 << 63)             # bit 63 (constant 1)

    return state


# ── Batch encryption ───────────────────────────────────────────────────────────

def encrypt_batch(plaintexts: np.ndarray, key: int, rounds: int) -> np.ndarray:
    """
    Encrypt a batch of plaintexts (uint64 array) using GIFT-64.

    Args:
        plaintexts: np.ndarray of dtype uint64, shape (N,)
        key: 128-bit integer key
        rounds: number of GIFT-64 rounds

    Returns:
        np.ndarray of dtype uint64, shape (N,)
    """
    N = len(plaintexts)
    # Precompute round keys once
    round_keys = _key_schedule(key, rounds)
    ciphertexts = np.zeros(N, dtype=np.uint64)

    for i in range(N):
        state = int(plaintexts[i])

        for r in range(rounds):
            new_state = 0
            for j in range(16):
                nibble = (state >> (4 * j)) & 0xF
                new_state |= SBOX[nibble] << (4 * j)
            state = new_state
            state = _apply_perm(state)
            W0, W1 = round_keys[r]
            state ^= W0
            state ^= (W1 << 16)
            rc = RCONST[r % len(RCONST)]
            state ^= (rc & 0x3F)
            state ^= (1 << 63)

        ciphertexts[i] = state

    return ciphertexts


def encrypt(plaintext: Union[int, np.ndarray], key: int, rounds: int) -> Union[int, np.ndarray]:
    """Unified encrypt interface."""
    if isinstance(plaintext, np.ndarray):
        return encrypt_batch(plaintext, key, rounds)
    return encrypt_block(plaintext, key, rounds)


# ── Constants ──────────────────────────────────────────────────────────────────
BLOCK_SIZE = 64
KEY_SIZE   = 128
MAX_ROUNDS = 28
DEFAULT_KEY = 0xFEDCBA9876543210FEDCBA9876543210


if __name__ == "__main__":
    pt  = 0x0000000000000000
    key = DEFAULT_KEY
    ct1 = encrypt_block(pt, key, 1)
    ct4 = encrypt_block(pt, key, 4)
    print(f"GIFT-64 self-test:")
    print(f"  PT  = {pt:016X}")
    print(f"  CT1 = {ct1:016X}")
    print(f"  CT4 = {ct4:016X}")
    batch = np.array([pt, pt ^ 1, pt ^ 3], dtype=np.uint64)
    out   = encrypt_batch(batch, key, 2)
    print(f"  Batch(r=2): {[hex(x) for x in out]}")
