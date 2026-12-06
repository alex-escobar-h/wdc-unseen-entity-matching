import numpy as np
import pandas as pd

from ent_match.config import ALPHA, BOOTSTRAP_REPS, SEED
from ent_match.evaluation.bootstrap import (
    BootstrapWeights,
    pair_level_weights,
    percentile_interval,
    resampled_f1,
)
from ent_match.evaluation.metrics import confusion_counts, f1_from_counts

KEYS = ["classifier", "family", "cc", "size"]


def load_run(store):
    """Reads the run's test-pair table and prediction table and joins the true label onto every prediction row.
    Raises when a prediction has no test pair or a pair appears twice."""
    test_pairs = store.read("test_pairs")
    predictions = store.read("predictions")
    labelled = predictions.merge(
        test_pairs[["cc", "unseen", "pair_index", "label"]],
        on=["cc", "unseen", "pair_index"],
        how="left",
        validate="many_to_one",
    )
    if labelled["label"].isna().any():
        raise ValueError("a prediction has no matching test pair")
    return test_pairs, labelled


def f1_table(store, seed: int = SEED, reps: int = BOOTSTRAP_REPS, alpha: float = ALPHA):
    """One row per (classifier, family, cc, size, unseen): F1 with its product-level bootstrap confidence interval, the counts, precision, and recall.
    Pairs are ordered by pair_index so rows line up with the weight matrix of their test file.
    """
    test_pairs, labelled = load_run(store)
    weights = BootstrapWeights(test_pairs, seed, reps)
    rows = []
    for (*key, unseen), group in labelled.groupby(KEYS + ["unseen"]):
        group = group.sort_values("pair_index")
        counts = confusion_counts(group["label"], group["pred"])
        draws = resampled_f1(
            group["label"].to_numpy(),
            group["pred"].to_numpy(),
            weights.get(key[2], unseen),
        )
        low, high = percentile_interval(draws, alpha)
        precision = (
            counts["tp"] / (counts["tp"] + counts["fp"])
            if counts["tp"] + counts["fp"]
            else 0.0
        )
        recall = (
            counts["tp"] / (counts["tp"] + counts["fn"])
            if counts["tp"] + counts["fn"]
            else 0.0
        )
        rows.append(
            dict(zip(KEYS, key))
            | {
                "unseen": unseen,
                "f1": f1_from_counts(counts["tp"], counts["fp"], counts["fn"]),
                "f1_low": low,
                "f1_high": high,
            }
            | counts
            | {"precision": precision, "recall": recall}
        )
    return pd.DataFrame(rows)


def gap_table(
    store, seed: int = SEED, reps: int = BOOTSTRAP_REPS, alpha: float = ALPHA
):
    """One row per (classifier, family, cc, size): the generalization gap, F1(0% unseen) minus F1(100% unseen), with a percentile confidence interval.
    The two test files have their own weight matrices, so their bootstrap samples are independent.
    """
    test_pairs, labelled = load_run(store)
    weights = BootstrapWeights(test_pairs, seed, reps)
    rows = []
    for key, group in labelled.groupby(KEYS):
        draws = {}
        for unseen in (0, 100):
            part = group[group["unseen"] == unseen].sort_values("pair_index")
            draws[unseen] = resampled_f1(
                part["label"].to_numpy(),
                part["pred"].to_numpy(),
                weights.get(key[2], unseen),
            )
        gaps = draws[0] - draws[100]
        point = {}
        for unseen in (0, 100):
            part = group[group["unseen"] == unseen]
            counts = confusion_counts(part["label"], part["pred"])
            point[unseen] = f1_from_counts(counts["tp"], counts["fp"], counts["fn"])
        low, high = percentile_interval(gaps, alpha)
        rows.append(
            dict(zip(KEYS, key))
            | {
                "f1_unseen_0": point[0],
                "f1_unseen_100": point[100],
                "gap": point[0] - point[100],
                "gap_low": low,
                "gap_high": high,
            }
        )
    return pd.DataFrame(rows)


def width_comparison(
    store, seed: int = SEED, reps: int = BOOTSTRAP_REPS, alpha: float = ALPHA
):
    """Compares the width of the product-level confidence interval with a pair-level confidence interval for every F1 observation, to show how much narrower ignoring the product structure would make it.
    Pair-level resampling is used only here."""
    test_pairs, labelled = load_run(store)
    weights = BootstrapWeights(test_pairs, seed, reps)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    rows = []
    for (*key, unseen), group in labelled.groupby(KEYS + ["unseen"]):
        group = group.sort_values("pair_index")
        labels, preds = group["label"].to_numpy(), group["pred"].to_numpy()
        product_low, product_high = percentile_interval(
            resampled_f1(labels, preds, weights.get(key[2], unseen)), alpha
        )
        pair_low, pair_high = percentile_interval(
            resampled_f1(labels, preds, pair_level_weights(len(group), rng, reps)),
            alpha,
        )
        rows.append(
            dict(zip(KEYS, key))
            | {
                "unseen": unseen,
                "product_width": product_high - product_low,
                "pair_width": pair_high - pair_low,
            }
        )
    table = pd.DataFrame(rows)
    table["ratio"] = table["pair_width"] / table["product_width"]
    return table


def selection_flags(store):
    """Selection rows that need a comment in the paper: best hyperparameter value at the edge of its grid, and logistic regression fits that did not converge."""
    selection = store.read("selection")
    flagged = selection[
        selection["best_at_grid_edge"] | (selection["converged"] == False)
    ]  # noqa: E712 (nullable boolean)
    return flagged[
        KEYS + ["best_params", "best_at_grid_edge", "converged"]
    ].reset_index(drop=True)
