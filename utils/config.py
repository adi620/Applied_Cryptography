"""Global configuration and constants."""

try:
    import torch
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    DEVICE = "cpu"

BATCH_SIZE          = 256
MAX_EPOCHS          = 10
LR                  = 1e-3
WEIGHT_DECAY        = 1e-4
EARLY_STOP_PATIENCE = 3
STOP_ACCURACY_THRESHOLD = 0.52
MAX_ROUNDS_TO_TRY   = 12


def get_round_step(r: int) -> int:
    if r < 6:
        return 1
    elif r < 12:
        return 2
    else:
        return 4


def get_round_sequence(max_r: int = 12) -> list:
    rounds = []
    r = 1
    while r <= max_r:
        rounds.append(r)
        r += get_round_step(r)
    return rounds

GLOBAL_SEED = 42
