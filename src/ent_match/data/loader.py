from dataclasses import dataclass

import pandas as pd

from ent_match.config import CORNER_CASES, UNSEEN_SHARES
from ent_match.data.development_sets import (
    DevelopmentSet,
    path_to_test_set,
    train_path,
    all_development_sets,
    valid_path,
)

print(CORNER_CASES)
REQUIRED_COLUMNS = (
    "id_left",
    "brand_left",
    "title_left",
    "description_left",
    "price_left",
    "priceCurrency_left",
    "cluster_id_left",
    "id_right",
    "brand_right",
    "title_right",
    "description_right",
    "price_right",
    "priceCurrency_right",
    "cluster_id_right",
    "pair_id",
    "label",
    "is_hard_negative",
)

test_cache = {}


# read only instances; object only equal if 'a is b'
@dataclass(frozen=True, eq=False)
class SplitBundle:
    train: pd.DataFrame
    valid: pd.DataFrame
    tests: dict


def check_pairs(frame: pd.DataFrame, path):
    """Stop early when a table lacks a raw column or has a label that is not 0 or 1."""

    # Check if every raw column is present.
    missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")

    # check if every label is 0 or 1.
    bad_labels = set(frame["label"].unique()) - {0, 1}
    if bad_labels:
        raise ValueError(f"{path} has labels other than 0 and 1: {sorted(bad_labels)}")


def read_pairs(path):
    # "Read the file as a json object per line."; src: https://pandas.pydata.org/docs/reference/api/pandas.read_json.html
    frame = pd.read_json(path, lines=True)

    # check the columns and the labels.
    check_pairs(frame, path)

    # add pair_index, the row position, so later tables can refer to a pair by number.
    frame["pair_index"] = range(len(frame))
    return frame


def load_train(development_set: DevelopmentSet):
    """Load the training pairs of one development_set."""
    return read_pairs(train_path(development_set))


def load_valid(development_set: DevelopmentSet):
    """Load the validation pairs of one development_set."""
    return read_pairs(valid_path(development_set))


def load_test(cc: int, unseen: int):
    """Load one test set, reading its file once because all three sizes share it."""
    key = (cc, unseen)
    # read the file the first time this test set is asked for.
    if key not in test_cache:
        test_cache[key] = read_pairs(path_to_test_set(cc, unseen))
    # return a copy so a caller cannot change the cached table.
    return test_cache[key].copy()


def load_splits(development_set: DevelopmentSet):
    """Load everything one development_set needs, with the three test sets keyed by unseen share."""
    # load the training and validation pairs.
    train = load_train(development_set)
    valid = load_valid(development_set)

    # load the three test sets of the development_set's corner-case share.
    tests = {unseen: load_test(development_set.cc, unseen) for unseen in UNSEEN_SHARES}

    # bundle them.
    return SplitBundle(train, valid, tests)


def load_all_splits():
    """Load the bundles of all 9 training configurations."""
    return {
        development_set: load_splits(development_set)
        for development_set in all_development_sets()
    }


def load_all_tests():
    """Load all 9 test sets, keyed by (corner-case share, unseen share)."""
    return {(cc, un): load_test(cc, un) for cc in CORNER_CASES for un in UNSEEN_SHARES}
