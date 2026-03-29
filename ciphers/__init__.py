"""
Cipher registry — maps cipher names to their modules.
Each module exposes:
    encrypt(plaintext, key, rounds) -> int | ndarray
    encrypt_block(plaintext, key, rounds) -> int
    encrypt_batch(plaintexts, key, rounds) -> ndarray
    BLOCK_SIZE, KEY_SIZE, MAX_ROUNDS, DEFAULT_KEY
"""

from . import led, gift, speck, skinny, feistel, trivium, xor_cipher

REGISTRY = {
    "LED":        led,
    "GIFT":       gift,
    "SPECK":      speck,
    "SKINNY":     skinny,
    "FeistelToy": feistel,
    "Trivium":    trivium,
    "XORCipher":  xor_cipher,
}

__all__ = [
    "REGISTRY",
    "led", "gift", "speck", "skinny", "feistel", "trivium", "xor_cipher",
]
