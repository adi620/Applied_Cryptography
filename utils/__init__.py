from .metrics import numpy_bitwise_accuracy, numpy_hamming_distance, is_learning
from .seed import set_seed
from .config import (BATCH_SIZE, MAX_EPOCHS, LR, EARLY_STOP_PATIENCE,
                     STOP_ACCURACY_THRESHOLD, MAX_ROUNDS_TO_TRY, get_round_sequence)
from .logger import logger   # singleton experiment logger

try:
    import torch
    from .metrics import bitwise_accuracy, hamming_distance
    from .config import DEVICE
except ImportError:
    pass
