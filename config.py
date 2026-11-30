"""Shared configuration for the Fashion-MNIST ensemble diversity project.

Locked decisions from SPEC.md Section 9 (D1-D5) and Section 8.1.
All training, data loading, and evaluation code reads from this file.
"""

# Dataset (SPEC Section 3)
DATASET_NAME = "Fashion-MNIST"
NUM_CLASSES = 10
N_TRAIN = 60_000
N_TEST = 10_000
NORM_MEAN = 0.2860
NORM_STD = 0.3530

# Fixed training recipe (SPEC D5)
OPTIMIZER = "Adam"
LR = 1e-3
BATCH_SIZE = 128
EPOCHS = 10
EVAL_BATCH_SIZE = 256

# Ensemble A: Seed diversity (SPEC D2)
# Full 60k training set; init & shuffle seed varies.
ENSEMBLE_A = {
    "A1": {"init_seed": 0, "bootstrap_seed": None},
    "A2": {"init_seed": 1, "bootstrap_seed": None},
    "A3": {"init_seed": 2, "bootstrap_seed": None},
}

# Ensemble B: Bootstrap diversity (SPEC D3)
# Shared init & shuffle seed 0; 60k bootstrap samples drawn with replacement.
ENSEMBLE_B = {
    "B1": {"init_seed": 0, "bootstrap_seed": 100},
    "B2": {"init_seed": 0, "bootstrap_seed": 101},
    "B3": {"init_seed": 0, "bootstrap_seed": 102},
}

MODELS = {**ENSEMBLE_A, **ENSEMBLE_B}
MODEL_IDS = ["A1", "A2", "A3", "B1", "B2", "B3"]
