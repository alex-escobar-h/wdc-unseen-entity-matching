from itertools import combinations

import numpy as np
import pandas as pd

ATTRIBUTES_FOR_MISSING = ("title", "brand")
# The three kinds of pair in a test set, in display order.
PAIR_KINDS = ("match", "hard negative", "random negative")


def offer_ids(frame: pd.DataFrame):
    """Collect every offer id that appears on either side of a pair."""
    return set(frame["id_left"]) | set(frame["id_right"])


def product_ids(frame: pd.DataFrame):
    """Collect every product id (cluster_id) that appears on either side of a pair."""
    return set(frame["cluster_id_left"]) | set(frame["cluster_id_right"])


def pair_keys(frame: pd.DataFrame):
    """Give each pair a key that ignores order, so (a, b) and (b, a) are the same pair."""
    low = np.minimum(frame["id_left"].to_numpy(), frame["id_right"].to_numpy())
    high = np.maximum(frame["id_left"].to_numpy(), frame["id_right"].to_numpy())
    return set(zip(low.tolist(), high.tolist()))


def missing_rate(column: pd.Series):
    """Share of entries that are null or empty after trimming whitespace."""
    empty = column.isna() | column.fillna("").astype(str).str.strip().eq("")
    return float(empty.mean())


def missing_values(frame: pd.DataFrame):
    """Missing rate of title and brand, averaged over the left and right side."""
    row = {}
    for attribute in ATTRIBUTES_FOR_MISSING:
        left = missing_rate(frame[f"{attribute}_left"])
        right = missing_rate(frame[f"{attribute}_right"])
        row[f"{attribute}_missing"] = (left + right) / 2
    return row


def count_label_conflicts(frame: pd.DataFrame):
    # key each row by its unordered pair.
    keyed = pd.DataFrame(
        {
            "low": np.minimum(
                frame["id_left"].to_numpy(), frame["id_right"].to_numpy()
            ),
            "high": np.maximum(
                frame["id_left"].to_numpy(), frame["id_right"].to_numpy()
            ),
            "label": frame["label"].to_numpy(),
        }
    )
    # count the keys that carry more than one label.
    labels_per_pair = keyed.groupby(["low", "high"])["label"].nunique()
    return int((labels_per_pair > 1).sum())


def split_summary(name: str, frame: pd.DataFrame):
    """Sizes, label counts, hard-negative counts, duplicates, and conflicts of one split."""
    matches = frame["label"] == 1
    return {
        "split": name,
        "pairs": len(frame),
        "matches": int(matches.sum()),
        "match_share": float(matches.mean()),
        "hard_negatives": int(frame["is_hard_negative"].sum()),
        "hard_negative_matches": int(frame.loc[matches, "is_hard_negative"].sum()),
        "offers": len(offer_ids(frame)),
        "products": len(product_ids(frame)),
        "duplicate_pairs": len(frame) - len(pair_keys(frame)),
        "label_conflicts": count_label_conflicts(frame),
    }


def pairs_per_product(frame: pd.DataFrame):
    """For each product, the number of distinct pairs that touch it on either side."""
    # key each distinct pair by its unordered offer ids and its two products.
    keys = pd.DataFrame(
        {
            "low": np.minimum(
                frame["id_left"].to_numpy(), frame["id_right"].to_numpy()
            ),
            "high": np.maximum(
                frame["id_left"].to_numpy(), frame["id_right"].to_numpy()
            ),
            "left": frame["cluster_id_left"].to_numpy(),
            "right": frame["cluster_id_right"].to_numpy(),
        }
    ).drop_duplicates(subset=["low", "high"])
    # list each pair once per product it touches, then count per product.
    touching = pd.concat(
        [
            keys[["low", "high", "left"]].set_axis(["low", "high", "product"], axis=1),
            keys[["low", "high", "right"]].set_axis(["low", "high", "product"], axis=1),
        ]
    ).drop_duplicates()
    return touching.groupby("product").size()


def pair_kind(frame: pd.DataFrame):
    """The pair kind of each row (match, hard negative, or random negative)."""
    kind = np.where(
        frame["label"] == 1,
        "match",
        np.where(frame["is_hard_negative"] == 1, "hard negative", "random negative"),
    )
    return pd.Series(kind, index=frame.index)


def example_pairs(frame: pd.DataFrame):
    """The first pair of each kind in file order, for the example table in the notebook."""
    kinds = pair_kind(frame)
    firsts = [frame[kinds == name].iloc[0] for name in PAIR_KINDS]
    examples = pd.DataFrame(firsts).reset_index(drop=True)
    examples.insert(0, "kind", PAIR_KINDS)
    return examples


def structure_summary(frame: pd.DataFrame):
    """How offers, products, match pairs, and pairs relate to each other in one split."""
    # list each offer with its product, taken from both sides of every pair.
    left = frame[["id_left", "cluster_id_left"]].set_axis(["offer", "product"], axis=1)
    right = frame[["id_right", "cluster_id_right"]].set_axis(
        ["offer", "product"], axis=1
    )
    offers = pd.concat([left, right]).drop_duplicates()
    offers_per_product = offers.groupby("product")["offer"].nunique()
    products_per_offer = offers.groupby("offer")["product"].nunique()

    # count match pairs that cross products and non-match pairs inside one product.
    same_product = frame["cluster_id_left"] == frame["cluster_id_right"]
    matches = frame["label"] == 1

    # count the distinct match pairs of each product.
    match_frame = frame[matches]
    match_keys = pd.DataFrame(
        {
            "product": match_frame["cluster_id_left"].to_numpy(),
            "low": np.minimum(
                match_frame["id_left"].to_numpy(), match_frame["id_right"].to_numpy()
            ),
            "high": np.maximum(
                match_frame["id_left"].to_numpy(), match_frame["id_right"].to_numpy()
            ),
        }
    ).drop_duplicates()
    match_pairs_per_product = match_keys.groupby("product").size()
    # count the distinct pairs that touch each product, on either side.
    pairs_touching_product = pairs_per_product(frame)
    # collect the numbers.
    return {
        "offers_per_product_min": int(offers_per_product.min()),
        "offers_per_product_max": int(offers_per_product.max()),
        "products_with_two_offers": int((offers_per_product == 2).sum()),
        "offers_with_several_products": int((products_per_offer > 1).sum()),
        "cross_product_matches": int((matches & ~same_product).sum()),
        "same_product_nonmatches": int((~matches & same_product).sum()),
        "products_without_match_pair": len(offers_per_product)
        - len(match_pairs_per_product),
        "match_pairs_per_product_max": int(match_pairs_per_product.max()),
        "pairs_per_product_mean": float(pairs_touching_product.mean()),
        "pairs_per_product_min": int(pairs_touching_product.min()),
        "pairs_per_product_max": int(pairs_touching_product.max()),
    }


def describe(name: str, frame: pd.DataFrame):
    """Split summary, structure, and missing values for one split, as one table row."""
    return {
        **split_summary(name, frame),
        **structure_summary(frame),
        **missing_values(frame),
    }


def overlap_with_reference(frame: pd.DataFrame, reference_frames: list):
    """How much of one split is already in the reference splits (offers, products, pairs)."""
    # pool the reference splits; for a test set the reference is training plus validation.
    reference = pd.concat(reference_frames)
    # compare offers, products, and unordered pairs.
    shared_offers = offer_ids(frame) & offer_ids(reference)
    shared_products = product_ids(frame) & product_ids(reference)
    shared_pairs = pair_keys(frame) & pair_keys(reference)
    # count the pairs that have at least one shared offer.
    touches_shared = frame["id_left"].isin(shared_offers) | frame["id_right"].isin(
        shared_offers
    )
    return {
        "shared_offers": len(shared_offers),
        "shared_products": len(shared_products),
        "products_seen_share": len(shared_products) / len(product_ids(frame)),
        "shared_pairs": len(shared_pairs),
        "pairs_touching_shared_offer": int(touches_shared.sum()),
    }


def overlap_between(first: pd.DataFrame, second: pd.DataFrame):
    """Offers and products that two splits have in common."""
    return {
        "shared_offers": len(offer_ids(first) & offer_ids(second)),
        "shared_products": len(product_ids(first) & product_ids(second)),
    }


def audit_splits(bundles: dict):
    """One table row per split of every development_set, with overlap against what each split is tested against."""
    rows = []
    for development_set, bundle in bundles.items():
        base = {"cc": development_set.cc, "size": development_set.size}
        # the training split has nothing to overlap with.
        rows.append({**base, **describe("train", bundle.train)})
        # validation is compared with training.
        rows.append(
            {
                **base,
                **describe("valid", bundle.valid),
                **overlap_with_reference(bundle.valid, [bundle.train]),
            }
        )
        # each test set is compared with the development split (training plus validation).
        for unseen, frame in bundle.tests.items():
            rows.append(
                {
                    **base,
                    **describe(f"test{unseen}", frame),
                    **overlap_with_reference(frame, [bundle.train, bundle.valid]),
                }
            )
    return pd.DataFrame(rows)


def audit_test_files(test_sets: dict):
    """One table row per test file, keyed by corner-case share and unseen share."""
    rows = []
    for (cc, unseen), frame in sorted(test_sets.items()):
        rows.append({"cc": cc, "unseen": unseen, **describe("test", frame)})
    return pd.DataFrame(rows)


def audit_test_overlaps(test_sets: dict):
    """Offers and products shared by every pair of test files."""
    rows = []
    for first, second in combinations(sorted(test_sets), 2):
        rows.append(
            {
                "cc_first": first[0],
                "unseen_first": first[1],
                "cc_second": second[0],
                "unseen_second": second[1],
                **overlap_between(test_sets[first], test_sets[second]),
            }
        )
    return pd.DataFrame(rows)
