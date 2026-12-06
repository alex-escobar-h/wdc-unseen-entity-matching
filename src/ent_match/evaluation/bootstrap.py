import numpy as np
import pandas as pd

from ent_match.config import ALPHA, BOOTSTRAP_REPS, CORNER_CASES, SEED, UNSEEN_SHARES
from ent_match.evaluation.metrics import f1_from_counts


def pair_weights_from_product_weights(
    frame: pd.DataFrame, product_weights: np.ndarray, product_row: dict
):
    """Turns product weights (one row per bootstrap sample) into pair weights.
    A match pair gets the weight of its product, and a non-match pair gets the product of the weights of its two products. Raises a ValueError when a non-match pair joins two offers of the same product.
    """
    left = np.array([product_row[p] for p in frame["cluster_id_left"]])
    right = np.array([product_row[p] for p in frame["cluster_id_right"]])
    is_match = frame["label"].to_numpy() == 1
    if (~is_match & (left == right)).any():
        raise ValueError("a non-match pair joins two offers of the same product")
    return np.where(
        is_match,
        product_weights[:, left],
        product_weights[:, left] * product_weights[:, right],
    )


def product_level_weights(frame: pd.DataFrame, rng: np.random.Generator, reps: int):
    """Draws, for each bootstrap sample, how many times each product of the test file is picked when picking as many products as the file has, with equal chances.
    Returns one weight per pair and bootstrap sample as an array of shape (reps, pairs), in the row order of the frame.
    """
    # src: https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.multinomial.html
    products = sorted(set(frame["cluster_id_left"]) | set(frame["cluster_id_right"]))
    product_row = {p: row for row, p in enumerate(products)}
    counts = rng.multinomial(
        len(products), np.full(len(products), 1 / len(products)), size=reps
    ).astype(float)
    return pair_weights_from_product_weights(frame, counts, product_row)


def pair_level_weights(n_pairs: int, rng: np.random.Generator, reps: int):
    """Draws pair-level bootstrap weights, used to show how narrower such intervals would be."""
    return rng.multinomial(n_pairs, np.full(n_pairs, 1 / n_pairs), size=reps).astype(
        float
    )


class BootstrapWeights:
    """One weight matrix per test file, made from a seed sequence spawned over all test files in sorted order.
    The same matrix is reused for every classifier, family, and size, so differences between them are paired.
    """

    # "NumPy allows you to spawn new (with very high probability) independent BitGenerator and Generator instances via their spawn() method."
    # src: https://numpy.org/doc/stable/reference/random/parallel.html

    def __init__(
        self, test_pairs: pd.DataFrame, seed: int = SEED, reps: int = BOOTSTRAP_REPS
    ):
        self.reps = reps
        self.frames = {
            key: frame.sort_values("pair_index").reset_index(drop=True)
            for key, frame in test_pairs.groupby(["cc", "unseen"])
        }
        keys = [(cc, unseen) for cc in CORNER_CASES for unseen in UNSEEN_SHARES]
        if sorted(self.frames) != sorted(keys):
            raise ValueError(
                f"test pairs cover {sorted(self.frames)}, expected {sorted(keys)}"
            )
        children = np.random.SeedSequence(seed).spawn(len(keys))
        self.seeds = dict(zip(sorted(keys), children))
        self.cache = {}

    def get(self, cc: int, unseen: int):

        key = (cc, unseen)
        if key not in self.cache:
            self.cache[key] = product_level_weights(
                self.frames[key], np.random.default_rng(self.seeds[key]), self.reps
            )
        return self.cache[key]


def resampled_f1(labels: np.ndarray, preds: np.ndarray, weights: np.ndarray):
    labels = labels.astype(bool)
    preds = preds.astype(bool)
    tp = weights @ (labels & preds).astype(float)
    fp = weights @ (~labels & preds).astype(float)
    fn = weights @ (labels & ~preds).astype(float)
    return f1_from_counts(tp, fp, fn)


def percentile_interval(values: np.ndarray, alpha: float = ALPHA):
    ordered = np.sort(values)
    drop = int(len(ordered) * alpha / 2)
    return float(ordered[drop]), float(ordered[len(ordered) - 1 - drop])
