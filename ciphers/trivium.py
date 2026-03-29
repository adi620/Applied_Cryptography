"""
Trivium Stream Cipher (De Canniere & Preneel, 2005) — fixed for ML experiments.

Key  : 80 bits
IV   : 80 bits (derived per sample from plaintext so each sample has a unique keystream)
State: 288 bits (three shift registers A=93, B=84, C=111)

ML-experiment design:
    In a standard stream cipher, all plaintexts share the same keystream, making
    the mapping P -> C trivially learnable (just XOR a constant mask).  To make
    the experiment meaningful, we derive the IV from the plaintext value, so each
    sample gets a unique keystream.  The ML model must therefore learn the
    composition  P -> KeyStream(K, P) -> C = P XOR KeyStream(K,P),  which is a
    genuinely hard function for large rounds and easy for very small init rounds.

Integration contract (matches all other ciphers):
    BLOCK_SIZE  = 64
    KEY_SIZE    = 80
    MAX_ROUNDS  = 576          (half of standard 1152; enough for experiments)
    DEFAULT_KEY = int
    encrypt_block(plaintext, key, rounds) -> int
    encrypt_batch(plaintexts, key, rounds) -> np.ndarray
    encrypt(plaintext, key, rounds) -> int | ndarray

"rounds" = number of initialisation clock cycles before keystream extraction.
Fewer rounds => weaker initialisation => more learnable by ML.
Typical interesting range for experiments: 10 – 200 init cycles.
"""

import numpy as np
from typing import Union

BLOCK_SIZE  = 64
KEY_SIZE    = 80
MAX_ROUNDS  = 576          # half of standard 1152 — enough for experiments
DEFAULT_KEY = 0x0123456789ABCDEF01   # 80-bit key

MASK80 = (1 << 80) - 1
MASK64 = 0xFFFFFFFFFFFFFFFF


# ── Low-level Trivium routines ─────────────────────────────────────────────────

def _bits80(val: int) -> np.ndarray:
    """Unpack 80-bit integer to bit array (LSB first), dtype uint8."""
    return np.array([(val >> i) & 1 for i in range(80)], dtype=np.uint8)


def _init_state(k_bits: np.ndarray, v_bits: np.ndarray) -> np.ndarray:
    """Initialise the 288-bit Trivium state vector."""
    s = np.zeros(288, dtype=np.uint8)
    s[0:80]    = k_bits          # register A: key in bits 0-79
    s[93:173]  = v_bits          # register B: IV  in bits 93-172
    s[285:288] = 1               # register C: last 3 bits set to 1
    return s


def _clock_n(s: np.ndarray, n: int) -> np.ndarray:
    """
    Clock the 288-bit state n times (in-place).
    Returns the n keystream bits generated.
    This inner loop is the performance bottleneck; kept as simple NumPy.
    """
    stream = np.empty(n, dtype=np.uint8)
    for i in range(n):
        t1 = s[65]  ^ s[92]
        t2 = s[161] ^ s[176]
        t3 = s[242] ^ s[287]
        stream[i] = t1 ^ t2 ^ t3

        t1 ^= (s[90] & s[91]) ^ s[170]
        t2 ^= (s[174] & s[175]) ^ s[263]
        t3 ^= (s[285] & s[286]) ^ s[68]

        s[1:93]    = s[0:92]
        s[0]       = t3
        s[94:177]  = s[93:176]
        s[93]      = t1
        s[178:288] = s[177:287]
        s[177]     = t2
    return stream


def _bits_to_uint64(bits: np.ndarray) -> int:
    """Pack 64 bits (MSB first) into a Python int."""
    out = np.zeros(8, dtype=np.uint8)
    for i in range(64):
        if bits[i]:
            out[i // 8] |= 1 << (7 - (i % 8))
    return int.from_bytes(bytes(out), 'big')


def _keystream_for(key: int, iv: int, rounds: int) -> int:
    """
    Run Trivium with `rounds` init clocks using (key, iv), return 64-bit keystream.
    """
    k_bits = _bits80(key & MASK80)
    v_bits = _bits80(iv  & MASK80)
    s      = _init_state(k_bits, v_bits)
    _clock_n(s, rounds)          # warm-up: discard all output
    stream = _clock_n(s, BLOCK_SIZE)
    return _bits_to_uint64(stream)


# ── Public API ─────────────────────────────────────────────────────────────────

def encrypt_block(plaintext: int, key: int, rounds: int) -> int:
    """
    Encrypt a 64-bit plaintext with Trivium.

    IV is derived from the plaintext so that each message uses a unique
    keystream — this makes the ML learning task genuinely meaningful.

    plaintext : 64-bit integer
    key       : 80-bit integer
    rounds    : number of initialisation clock cycles (smaller = weaker)
    """
    iv  = plaintext & MASK80   # use plaintext as the 80-bit IV
    ks  = _keystream_for(key & MASK80, iv, min(rounds, MAX_ROUNDS))
    return (plaintext ^ ks) & MASK64


def encrypt_batch(plaintexts: np.ndarray, key: int, rounds: int) -> np.ndarray:
    """
    Encrypt a batch of 64-bit plaintexts using Trivium.
    Each plaintext uses itself as the IV => unique keystreams.

    Args:
        plaintexts : np.ndarray dtype uint64, shape (N,)
        key        : 80-bit integer
        rounds     : number of initialisation clock cycles
    Returns:
        np.ndarray dtype uint64, shape (N,)
    """
    n_rounds = min(rounds, MAX_ROUNDS)
    key_val  = key & MASK80
    k_bits   = _bits80(key_val)
    N        = len(plaintexts)
    out      = np.zeros(N, dtype=np.uint64)

    for i in range(N):
        pt_val  = int(plaintexts[i])
        iv_val  = pt_val & MASK80        # unique IV per plaintext
        v_bits  = _bits80(iv_val)
        s       = _init_state(k_bits.copy(), v_bits)
        _clock_n(s, n_rounds)            # warm-up
        stream  = _clock_n(s, BLOCK_SIZE)
        ks_int  = _bits_to_uint64(stream)
        out[i]  = np.uint64((pt_val ^ ks_int) & MASK64)

    return out


def encrypt(plaintext: Union[int, np.ndarray], key: int, rounds: int):
    """Unified interface: int or ndarray."""
    if isinstance(plaintext, np.ndarray):
        return encrypt_batch(plaintext, key, rounds)
    return encrypt_block(plaintext, key, rounds)


# ── Self-test ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    key = DEFAULT_KEY
    pt  = 0x0123456789ABCDEF

    print("Trivium self-test (plaintext-as-IV design):")
    for r in [10, 50, 100, 200]:
        ct = encrypt_block(pt, key, r)
        print("  init_rounds={:<5d}  CT=0x{:016X}".format(r, ct))

    # Verify batch/single consistency
    batch = np.array([pt, pt ^ 1, pt ^ 0xFF], dtype=np.uint64)
    out   = encrypt_batch(batch, key, 50)
    for i, p in enumerate(batch):
        s = encrypt_block(int(p), key, 50)
        assert s == int(out[i]), "Mismatch at {}".format(i)
    print("  Batch/single consistency: PASS")

    # Verify different plaintexts give different ciphertexts
    cts = [encrypt_block(pt + j, key, 50) for j in range(5)]
    assert len(set(cts)) == 5, "Collision detected"
    print("  All distinct CTs: PASS")

    # Verify different round counts give different outputs
    ct_r10  = encrypt_block(pt, key, 10)
    ct_r100 = encrypt_block(pt, key, 100)
    assert ct_r10 != ct_r100, "Same output for different rounds"
    print("  Different rounds => different CTs: PASS")
