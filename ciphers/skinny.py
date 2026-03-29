"""
SKINNY-64/128 Lightweight Block Cipher Implementation
Block size: 64 bits | Key size: 128 bits (tweakey) | Max rounds: 36

Reference: Beierle et al., "The SKINNY Family of Block Ciphers", CRYPTO 2016
"""

import numpy as np
from typing import Union

BLOCK_SIZE  = 64
KEY_SIZE    = 128
MAX_ROUNDS  = 36
DEFAULT_KEY = 0xDEADBEEFCAFEBABEDEADBEEFCAFEBABE

# 4-bit S-box
SBOX = [0xC, 0x6, 0x9, 0x0, 0x1, 0xA, 0x2, 0xB,
        0x3, 0x8, 0x5, 0xD, 0x4, 0xE, 0x7, 0xF]

SBOX_INV = [SBOX.index(i) for i in range(16)]

# ShiftRows permutation on 4x4 nibble state (row i shifts left by i)
SHIFT = [0, 1, 2, 3]  # shift amounts per row

# Round constants (LFSR-based, 6 bits)
def _gen_rconst(n):
    """Generate n round constants via LFSR."""
    rc_list = []
    rc = 0
    for _ in range(n):
        rc_list.append(rc)
        # x^6 + x + 1 feedback
        fb = ((rc >> 5) ^ (rc >> 4)) & 1
        rc = ((rc << 1) | fb) & 0x3F
    return rc_list

RCONST = _gen_rconst(MAX_ROUNDS)


def _int_to_nibbles(val, n=16):
    """Convert integer to list of n nibbles (big-endian)."""
    return [(val >> (4 * (n - 1 - i))) & 0xF for i in range(n)]

def _nibbles_to_int(nib):
    r = 0
    for v in nib:
        r = (r << 4) | (v & 0xF)
    return r


def _sub_cells(nib):
    return [SBOX[v] for v in nib]

def _shift_rows(nib):
    # State is 4x4; row i shifts left by i nibbles
    rows = [nib[i*4:(i+1)*4] for i in range(4)]
    shifted = []
    for i, row in enumerate(rows):
        shifted.extend(row[i:] + row[:i])
    return shifted

def _mix_columns(nib):
    """
    MixColumns: M = [[1,0,1,1],[1,0,0,0],[0,1,1,0],[1,0,1,0]]
    over GF(2^4) — but SKINNY uses simple XOR (binary matrix).
    """
    out = [0] * 16
    for c in range(4):
        s = [nib[r*4 + c] for r in range(4)]
        # Binary matrix multiplication (XOR only)
        out[0*4+c] = s[0] ^ s[2] ^ s[3]
        out[1*4+c] = s[0]
        out[2*4+c] = s[1] ^ s[2]
        out[3*4+c] = s[0] ^ s[2]
    return out

def _add_constants(nib, step):
    rc = RCONST[step % MAX_ROUNDS]
    out = nib[:]
    out[0] ^= (rc & 0xF)
    out[4] ^= ((rc >> 4) & 0x3)
    out[8] ^= 0x2
    return out

def _add_tweakey(nib, tk):
    """XOR top two rows of state with corresponding tweakey nibbles."""
    out = nib[:]
    for i in range(8):
        out[i] ^= tk[i]
    return out

def _tweakey_schedule(key, rounds):
    """Generate per-round tweakey words (first 8 nibbles used per round)."""
    # Split 128-bit key into two 64-bit halves
    tk1 = _int_to_nibbles((key >> 64) & 0xFFFFFFFFFFFFFFFF)
    tk2 = _int_to_nibbles(key & 0xFFFFFFFFFFFFFFFF)
    round_tks = []
    for _ in range(rounds):
        tk = [tk1[i] ^ tk2[i] for i in range(16)]
        round_tks.append(tk[:8])
        # Update TK1 (LFSR not needed for TK1 in SKINNY-64/128)
        tk1 = _permute_tk(tk1)
        # Update TK2 (apply LFSR)
        tk2 = _permute_tk(tk2)
        tk2 = [_lfsr_tk2(v) for v in tk2]
    return round_tks

_TK_PERM = [9,15,8,13,10,14,12,11,0,1,2,3,4,5,6,7]

def _permute_tk(tk):
    return [tk[_TK_PERM[i]] for i in range(16)]

def _lfsr_tk2(x):
    """LFSR for TK2 in SKINNY-64: x -> (x << 1 | x >> 3) & 0xF xor bit."""
    return (((x << 1) ^ (x >> 3)) & 0xF) ^ ((x >> 3) & 1)


def encrypt_block(plaintext, key, rounds):
    """Encrypt a single 64-bit plaintext with 128-bit key for `rounds` rounds."""
    state = _int_to_nibbles(plaintext)
    round_tks = _tweakey_schedule(key, min(rounds, MAX_ROUNDS))
    for r in range(min(rounds, MAX_ROUNDS)):
        state = _sub_cells(state)
        state = _add_constants(state, r)
        state = _add_tweakey(state, round_tks[r])
        state = _shift_rows(state)
        state = _mix_columns(state)
    return _nibbles_to_int(state)


def encrypt_batch(plaintexts, key, rounds):
    """
    Batch encrypt using SKINNY-64/128.
    Args:
        plaintexts: np.ndarray dtype uint64, shape (N,)
        key: 128-bit integer
        rounds: number of rounds
    Returns:
        np.ndarray dtype uint64, shape (N,)
    """
    N = len(plaintexts)
    round_tks = _tweakey_schedule(key, min(rounds, MAX_ROUNDS))
    ciphertexts = np.zeros(N, dtype=np.uint64)
    for i in range(N):
        state = _int_to_nibbles(int(plaintexts[i]))
        for r in range(min(rounds, MAX_ROUNDS)):
            state = _sub_cells(state)
            state = _add_constants(state, r)
            state = _add_tweakey(state, round_tks[r])
            state = _shift_rows(state)
            state = _mix_columns(state)
        ciphertexts[i] = _nibbles_to_int(state)
    return ciphertexts


def encrypt(plaintext, key, rounds):
    """Unified encrypt interface."""
    if isinstance(plaintext, np.ndarray):
        return encrypt_batch(plaintext, key, rounds)
    return encrypt_block(plaintext, key, rounds)


if __name__ == "__main__":
    pt  = 0x06034F957724D19D
    key = DEFAULT_KEY
    ct1 = encrypt_block(pt, key, 1)
    ct4 = encrypt_block(pt, key, 4)
    print(f"SKINNY-64/128 self-test:")
    print(f"  PT  = {pt:016X}")
    print(f"  CT1 = {ct1:016X}")
    print(f"  CT4 = {ct4:016X}")
    batch = np.array([pt, pt ^ 1, pt ^ 0xFF], dtype=np.uint64)
    out   = encrypt_batch(batch, key, 3)
    for i, p in enumerate(batch):
        s = encrypt_block(int(p), key, 3)
        assert s == int(out[i]), f"Mismatch at {i}: {s:016X} vs {out[i]:016X}"
    print("  Batch/single consistency: PASS")
