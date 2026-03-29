"""
LED Lightweight Block Cipher Implementation
Block size: 64 bits | Key size: 64 bits

Reference: Guo et al., "The LED Block Cipher", CHES 2011
"""

import numpy as np
from typing import Union

BLOCK_SIZE  = 64
KEY_SIZE    = 64
MAX_ROUNDS  = 32
DEFAULT_KEY = 0xFEDCBA9876543210

# 4-bit S-box
SBOX = [
    0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD,
    0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2,
]

# MDS matrix rows (over GF(2^4), poly x^4+x+1)
MDS_ROWS = [
    [0x4, 0x1, 0x2, 0x2],
    [0x8, 0x6, 0x5, 0x6],
    [0xB, 0xE, 0xA, 0x9],
    [0x2, 0x2, 0xF, 0xB],
]

# Round constants (6 bits each, up to 48 steps)
RC = [
    0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3E,
    0x3D, 0x3B, 0x37, 0x2F, 0x1E, 0x3C,
    0x39, 0x33, 0x27, 0x0E, 0x1D, 0x3A,
    0x35, 0x2B, 0x16, 0x2C, 0x18, 0x30,
    0x21, 0x02, 0x05, 0x0B, 0x17, 0x2E,
    0x1C, 0x38,
]


def _gf_mul(a, b):
    """GF(2^4) multiply, irreducible poly x^4+x+1."""
    result = 0
    for _ in range(4):
        if b & 1:
            result ^= a
        hi = a & 0x8
        a  = (a << 1) & 0xF
        if hi:
            a ^= 0x3
        b >>= 1
    return result


def _int_to_state(val):
    nibbles = [(val >> (60 - 4 * i)) & 0xF for i in range(16)]
    return [nibbles[r * 4:(r + 1) * 4] for r in range(4)]


def _state_to_int(state):
    result = 0
    for r in range(4):
        for c in range(4):
            result = (result << 4) | (state[r][c] & 0xF)
    return result


def _key_to_nibbles(key):
    return [(key >> (60 - 4 * i)) & 0xF for i in range(16)]


def _sub_cells(state):
    return [[SBOX[n] for n in row] for row in state]


def _shift_rows(state):
    return [
        state[0][:],
        state[1][1:] + state[1][:1],
        state[2][2:] + state[2][:2],
        state[3][3:] + state[3][:3],
    ]


def _mix_columns(state):
    new_state = [[0] * 4 for _ in range(4)]
    for col in range(4):
        for row in range(4):
            val = 0
            for k in range(4):
                val ^= _gf_mul(MDS_ROWS[row][k], state[k][col])
            new_state[row][col] = val
    return new_state


def _add_constants(state, step):
    rc  = RC[step % len(RC)]
    out = [row[:] for row in state]
    # XOR upper nibble of RC into row0,col0 and lower nibble into row1,col0
    out[0][0] ^= (rc >> 3) & 0x7
    out[1][0] ^= rc & 0x7
    # Column index markers
    out[2][0] ^= 0x1
    out[3][0] ^= 0x2
    return out


def _add_key(state, key_nibbles):
    new_state = [row[:] for row in state]
    for r in range(4):
        for c in range(4):
            new_state[r][c] ^= key_nibbles[r * 4 + c]
    return new_state


def encrypt_block(plaintext, key, rounds):
    """Encrypt a 64-bit plaintext with 64-bit key for `rounds` LED steps."""
    state       = _int_to_state(plaintext & 0xFFFFFFFFFFFFFFFF)
    key_nibbles = _key_to_nibbles(key & 0xFFFFFFFFFFFFFFFF)
    state = _add_key(state, key_nibbles)
    for step in range(min(rounds, MAX_ROUNDS)):
        state = _add_constants(state, step)
        state = _sub_cells(state)
        state = _shift_rows(state)
        state = _mix_columns(state)
        state = _add_key(state, key_nibbles)
    return _state_to_int(state)


def encrypt_batch(plaintexts, key, rounds):
    """
    Batch encrypt uint64 array using LED.
    Args:
        plaintexts: np.ndarray uint64, shape (N,)
        key: 64-bit integer
        rounds: number of rounds
    Returns:
        np.ndarray uint64, shape (N,)
    """
    key_nibbles = _key_to_nibbles(key & 0xFFFFFFFFFFFFFFFF)
    n_rounds    = min(rounds, MAX_ROUNDS)
    N = len(plaintexts)
    out = np.zeros(N, dtype=np.uint64)
    for i in range(N):
        state = _int_to_state(int(plaintexts[i]))
        state = _add_key(state, key_nibbles)
        for step in range(n_rounds):
            state = _add_constants(state, step)
            state = _sub_cells(state)
            state = _shift_rows(state)
            state = _mix_columns(state)
            state = _add_key(state, key_nibbles)
        out[i] = _state_to_int(state)
    return out


def encrypt(plaintext, key, rounds):
    """Unified interface: int or ndarray."""
    if isinstance(plaintext, np.ndarray):
        return encrypt_batch(plaintext, key, rounds)
    return encrypt_block(plaintext, key, rounds)


if __name__ == "__main__":
    pt  = 0x0123456789ABCDEF
    key = DEFAULT_KEY
    ct1 = encrypt_block(pt, key, 1)
    ct4 = encrypt_block(pt, key, 4)
    print(f"LED self-test:")
    print(f"  PT  = {pt:016X}")
    print(f"  CT1 = {ct1:016X}")
    print(f"  CT4 = {ct4:016X}")
    batch = np.array([pt, pt ^ 1, pt ^ 2], dtype=np.uint64)
    out   = encrypt_batch(batch, key, 2)
    for i, p in enumerate(batch):
        s = encrypt_block(int(p), key, 2)
        assert s == int(out[i]), f"Mismatch at {i}"
    print("  Batch/single consistency: PASS")
