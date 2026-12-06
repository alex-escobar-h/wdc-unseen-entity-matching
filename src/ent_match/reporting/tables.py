import pandas as pd

from ent_match.data.audit import PAIR_KINDS, example_pairs, pair_kind
from ent_match.data.development_sets import all_development_sets

# Text columns shown in the example-pair table.
EXAMPLE_COLUMNS = (
    "kind",
    "title_left",
    "title_right",
    "brand_left",
    "brand_right",
    "label",
    "is_hard_negative",
)


def format_benchmark_grid(audit):
    """The 9 training configurations with development sizes and the 3 test sets each."""
    rows = []
    for development_set in all_development_sets():
        part = audit[
            (audit["cc"] == development_set.cc)
            & (audit["size"] == development_set.size)
        ].set_index("split")
        rows.append(
            {
                "corner cases %": development_set.cc,
                "size": development_set.size,
                "train pairs": part.loc["train", "pairs"],
                "valid pairs": part.loc["valid", "pairs"],
                "test pairs (each of 3 sets)": part.loc["test0", "pairs"],
            }
        )
    return pd.DataFrame(rows)


def format_class_balance(audit):
    """Match rate (%) of each split for each training configuration."""
    rows = []
    for development_set in all_development_sets():
        part = audit[
            (audit["cc"] == development_set.cc)
            & (audit["size"] == development_set.size)
        ].set_index("split")
        rows.append(
            {
                "corner cases %": development_set.cc,
                "size": development_set.size,
                "train %": round(part.loc["train", "match_share"] * 100, 1),
                "valid %": round(part.loc["valid", "match_share"] * 100, 1),
                "test %": round(part.loc["test0", "match_share"] * 100, 1),
            }
        )
    return pd.DataFrame(rows)


def format_test_composition(test_sets: dict):
    """Counts of matches, hard negativees, and random negativees in each test file."""
    rows = []
    for (cc, unseen), frame in sorted(test_sets.items()):
        kinds = pair_kind(frame).value_counts()
        rows.append(
            {
                "corner cases %": cc,
                "unseen %": unseen,
                "pairs": len(frame),
                **{name: int(kinds.get(name, 0)) for name in PAIR_KINDS},
            }
        )
    return pd.DataFrame(rows)


def format_examples(frame: pd.DataFrame):
    return example_pairs(frame)[list(EXAMPLE_COLUMNS)]


def format_checklist(test_audit, split_audit):
    # Step 1: facts that hold for every test file (design section 2).
    expected_test = {
        "pairs": 4500,
        "matches": 500,
        "hard_negatives": 3000,
        "offers": 1000,
        "products": 500,
        "products_with_two_offers": 500,
        "duplicate_pairs": 0,
        "label_conflicts": 0,
        "hard_negative_matches": 0,
        "cross_product_matches": 0,
        "same_product_nonmatches": 0,
        "offers_with_several_products": 0,
        "products_without_match_pair": 0,
    }
    rows = []
    for column, expected in expected_test.items():
        observed = sorted(test_audit[column].unique())
        rows.append(
            {
                "check": f"test files: {column}",
                "expected": expected,
                "observed": observed,
                "pass": observed == [expected],
            }
        )

    valid = split_audit[split_audit["split"] == "valid"]
    rows.append(
        {
            "check": "valid: offers shared with train",
            "expected": 0,
            "observed": sorted(valid["shared_offers"].unique()),
            "pass": valid["shared_offers"].eq(0).all(),
        }
    )
    rows.append(
        {
            "check": "valid: share of products seen in train",
            "expected": 1.0,
            "observed": sorted(valid["products_seen_share"].unique()),
            "pass": valid["products_seen_share"].eq(1.0).all(),
        }
    )
    rows.append(
        {
            "check": "valid: pairs per size",
            "expected": "2500 / 3500 / 4500",
            "observed": " / ".join(str(v) for v in sorted(valid["pairs"].unique())),
            "pass": sorted(valid["pairs"].unique()) == [2500, 3500, 4500],
        }
    )
    # unseen-share overlap sanity (0% unseen touches under 1% of pairs; 100% unseen touches none).
    tests = split_audit[split_audit["split"].str.startswith("test")]
    zero = tests[tests["split"] == "test0"]
    full = tests[tests["split"] == "test100"]
    rows.append(
        {
            "check": "test 0% unseen: pairs touching dev offers < 1%",
            "expected": "< 45 of 4500",
            "observed": int(zero["pairs_touching_shared_offer"].max()),
            "pass": bool((zero["pairs_touching_shared_offer"] < 45).all()),
        }
    )
    rows.append(
        {
            "check": "test 100% unseen: pairs touching dev offers",
            "expected": 0,
            "observed": int(full["pairs_touching_shared_offer"].max()),
            "pass": bool(full["pairs_touching_shared_offer"].eq(0).all()),
        }
    )
    return pd.DataFrame(rows)
