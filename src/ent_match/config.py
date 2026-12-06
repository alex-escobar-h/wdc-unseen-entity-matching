from pathlib import Path

import numpy as np

# Folders
ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
CACHE_DIR = ROOT_DIR / "data" / "cache"
RUNS_DIR = ROOT_DIR / "results" / "runs"
FIGURES_DIR = ROOT_DIR / "figures"

# Benchmark values
CORNER_CASES = (20, 50, 80)
UNSEEN_SHARES = (0, 50, 100)
SIZES = ("small", "medium", "large")
TEST_PART = "gs"

# Names
FAMILY_NAMES = ("lexical", "embedding", "identifier", "hybrid")
CLASSIFIER_NAMES = ("logreg", "rf", "lgbm")

# Random seed and bootstrap settings
SEED = 42
BOOTSTRAP_REPS = 1000
ALPHA = 0.05

# Logistic regression: maximum iterations of the lbfgs solver (scikit-learn default is 100).
LOGREG_MAX_ITER = 1000

# Embedding model:
# sentence-transformers model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# dimensions
EMBEDDING_DIM = 384
# model's cache
EMBEDDING_CACHE_PATH = CACHE_DIR / "embeddings.npz"
EMBEDDING_BATCH_SIZE = 64
EMBEDDING_DEVICE = "cpu"

# Identifier features
MIN_CODE_LENGTH = 5
CODE_LENGTHS_TO_COMPARE = (4, 5, 6)
UNITS = (
    "tb",
    "gb",
    "mb",
    "mah",
    "ghz",
    "mhz",
    "hz",
    "kg",
    "mm",
    "cm",
    "ml",
    "oz",
    "lb",
    "inch",
    "g",
    "l",
    "w",
    "v",
)

# Classifier grids: values tried for each hyperparameter, in a fixed order (ties go to the first entry).
# src: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegressionCV.html
# "If Cs is as an int, then a grid of Cs values are chosen in a logarithmic scale between 1e-4 and 1e4."
LOGREG_C_GRID = tuple(float(c) for c in np.logspace(-4, 4, 10))
LOGREG_CLASS_WEIGHTS = (None, "balanced")
RF_MIN_SAMPLES_LEAF = (1, 5, 10, 20, 40)
RF_CLASS_WEIGHTS = (None, "balanced_subsample")
LGBM_NUM_LEAVES = (7, 15, 31, 63, 127)
LGBM_MIN_CHILD_SAMPLES = (5, 10, 20, 50, 100)
LGBM_IS_UNBALANCE = (False, True)
