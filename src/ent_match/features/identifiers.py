import re
import pandas as pd

from ent_match.config import CODE_LENGTHS_TO_COMPARE, MIN_CODE_LENGTH, UNITS
from ent_match.features.text import pair_titles

# Column names, in the order the features are returned.
IDENTIFIER_COLUMNS = (
    "ident_shared_code_count",
    "ident_both_have_code",
    "ident_code_conflict",
    "ident_shared_unit_count",
    "ident_both_have_unit",
    "ident_unit_conflict",
)

# Patterns: a token (letters, digits, - _ /), a number + 1-4 letter (such as "256gb"), and a number followed by a unit. .
CODE_TOKEN_PATTERN = re.compile(r"[a-z0-9][a-z0-9\-_/]*")
NUMBER_WITH_LETTERS_PATTERN = re.compile(r"\d+[a-z]{1,4}")
UNIT_PATTERN = re.compile(
    r"(?<![a-z0-9.,])(\d+(?:[.,]\d+)?)\s?("
    + "|".join(sorted(UNITS, key=len, reverse=True))
    + r")(?![a-z0-9])"
)


def extract_codes(title: str, min_length: int = MIN_CODE_LENGTH):
    """Returns the set of product codes in a cleaned title.
    A code is a token of at least min_length characters (after removing - _ /) that has both a letter and a digit and is not a number glued to a few letters.
    """
    # Look at every candidate token and drop the characters - _ /.
    codes = set()
    for token in CODE_TOKEN_PATTERN.findall(title):
        compact = re.sub(r"[^a-z0-9]", "", token)
        # Apply the length, letters-and-digits, and number-with-letters rules.
        if len(compact) < min_length:
            continue
        if not (re.search(r"\d", compact) and re.search(r"[a-z]", compact)):
            continue
        if NUMBER_WITH_LETTERS_PATTERN.fullmatch(compact):
            continue
        codes.add(compact)
    return codes


def has_code(title: str):
    """True when the cleaned title contains at least one product code."""
    return bool(extract_codes(title))


def extract_quantities(title: str):
    """Returns the measured quantities in a cleaned title as a dictionary from unit to the set of values found.
    A comma inside a number is read as a decimal point, so "10,000mah" gives the value 10.0.
    """
    quantities = {}
    for number, unit in UNIT_PATTERN.findall(title):
        quantities.setdefault(unit, set()).add(float(number.replace(",", ".")))
    return quantities


def pair_identifier_values(title_left: str, title_right: str):
    """Computes the six identifier features of one pair of cleaned titles and returns them as a list in IDENTIFIER_COLUMNS order."""

    # Product codes and measured quantities of both titles.
    codes_left = extract_codes(title_left)
    codes_right = extract_codes(title_right)
    quantities_left = extract_quantities(title_left)
    quantities_right = extract_quantities(title_right)

    # Code features (shared count, both have a code, both have codes but none in common).
    shared_codes = codes_left & codes_right
    both_have_code = bool(codes_left) and bool(codes_right)

    # Unit features (shared values, both have a measured quantity, a shared unit with no value in common).
    shared_units = quantities_left.keys() & quantities_right.keys()
    shared_values = sum(
        len(quantities_left[unit] & quantities_right[unit]) for unit in shared_units
    )
    unit_conflict = any(
        not (quantities_left[unit] & quantities_right[unit]) for unit in shared_units
    )
    return [
        len(shared_codes),
        int(both_have_code),
        int(both_have_code and not shared_codes),
        shared_values,
        int(bool(quantities_left) and bool(quantities_right)),
        int(unit_conflict),
    ]


def identifier_features(pairs: pd.DataFrame):
    """Computes the six identifier features for every pair and returns them as a table with the same index as the pairs."""
    # Clean the titles of both sides.
    left_titles, right_titles = pair_titles(pairs)

    # One row of six numbers per pair.
    rows = [
        pair_identifier_values(left, right)
        for left, right in zip(left_titles, right_titles)
    ]
    return pd.DataFrame(rows, columns=list(IDENTIFIER_COLUMNS), index=pairs.index)


def code_coverage(offer_titles: dict, lengths: tuple = CODE_LENGTHS_TO_COMPARE):
    """Counts how many offers contain a product code for each minimum code length in lengths.
    Run it on training offers only, so the choice of length never looks at test titles.
    """
    rows = []
    for length in lengths:
        with_code = sum(
            1 for title in offer_titles.values() if extract_codes(title, length)
        )
        rows.append(
            {
                "min_code_length": length,
                "offers": len(offer_titles),
                "offers_with_code": with_code,
                "share_with_code": with_code / len(offer_titles),
            }
        )
    return pd.DataFrame(rows)
