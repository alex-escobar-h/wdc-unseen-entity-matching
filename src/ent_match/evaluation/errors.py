import numpy as np
import pandas as pd


def kind_of(test_pairs: pd.DataFrame):
    """Kind of each pair: match, hard negative (a non-match flagged is_hard_negative), or random negative."""
    kind = np.where(
        test_pairs["label"] == 1,
        "match",
        np.where(test_pairs["is_hard_negative"], "hard negative", "random negative"),
    )
    return pd.Series(kind, index=test_pairs.index)


def code_status_of(test_pairs: pd.DataFrame):
    """Product-code availability of each pair: both titles, one title, or neither title has a product code."""
    count = test_pairs["has_code_left"].astype(int) + test_pairs[
        "has_code_right"
    ].astype(int)
    return count.map({2: "both titles", 1: "one title", 0: "no title"})


def joined(
    test_pairs: pd.DataFrame,
    predictions: pd.DataFrame,
    classifier: str,
    family: str,
    cc: int,
    size: str,
    unseen: int,
):
    """The pairs of one test file joined with one model's predictions, with the pair kind and code status added."""
    pred = predictions[
        (predictions["classifier"] == classifier)
        & (predictions["family"] == family)
        & (predictions["cc"] == cc)
        & (predictions["size"] == size)
        & (predictions["unseen"] == unseen)
    ]
    pairs = test_pairs[(test_pairs["cc"] == cc) & (test_pairs["unseen"] == unseen)]
    table = pairs.merge(
        pred[["pair_index", "pred", "score"]],
        on="pair_index",
        how="inner",
        validate="one_to_one",
    )
    if len(table) != len(pairs):
        raise ValueError("predictions do not cover every pair of the test file")
    table["kind"] = kind_of(table)
    table["code_status"] = code_status_of(table)
    return table


def error_rate_by(table: pd.DataFrame, column: str):
    """Share of pairs predicted wrongly, and the pair count, for each value of a column (kind or code_status)."""
    wrong = table["pred"] != table["label"]
    return (
        table.assign(wrong=wrong)
        .groupby(column)["wrong"]
        .agg(pairs="size", error_rate="mean")
        .reset_index()
    )


def ranked_mistakes(table: pd.DataFrame, n: int = 5):
    """The n false positives with the highest ranking score and the n false negatives with the lowest ranking score, for reading the titles."""
    false_positive = table[(table["pred"] == 1) & (table["label"] == 0)].nlargest(
        n, "score"
    )
    false_negative = table[(table["pred"] == 0) & (table["label"] == 1)].nsmallest(
        n, "score"
    )
    columns = [
        "kind",
        "title_left",
        "title_right",
        "score",
        "has_code_left",
        "has_code_right",
    ]
    return pd.concat(
        [
            false_positive.assign(mistake="false positive"),
            false_negative.assign(mistake="false negative"),
        ]
    )[["mistake"] + columns]
