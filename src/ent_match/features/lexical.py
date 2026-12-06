import re

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein
from sklearn.feature_extraction.text import TfidfVectorizer

from ent_match.features.text import collect_offer_titles, pair_titles

# Column names
LEXICAL_COLUMNS = (
    "lex_word_overlap",
    "lex_tfidf_cosine",
    "lex_edit_similarity",
    "lex_length_diff",
)


def fit_tfidf(train_pairs: pd.DataFrame):
    """Fits a TF-IDF vectorizer on the unique offers of the training pairs and returns it.
    Each offer is used once, however many pairs it appears in, and no validation or test title reaches the vocabulary or the weights.
    """
    # Collect each training offer once, with its cleaned title.
    offer_titles = collect_offer_titles([train_pairs])

    # Fit on those titles only.
    # src: https://scikit-learn.org/stable/common_pitfalls.html (12.2.1 How to avoid data leakage)
    # "Never include test data when using the `fit` and `fit_transform` methods."
    vectorizer = TfidfVectorizer()
    vectorizer.fit(list(offer_titles.values()))
    return vectorizer


def word_overlap(title_left: str, title_right: str):
    """Share of distinct words that the two titles have in common (Jaccard similarity), from 0 to 1."""
    words_left = set(re.findall(r"\w+", title_left))
    words_right = set(re.findall(r"\w+", title_right))
    union = words_left | words_right
    return len(words_left & words_right) / len(union) if union else 0.0


def length_difference(title_left: str, title_right: str):
    """Absolute difference in length between the two titles, counted in characters."""
    return abs(len(title_left) - len(title_right))


def edit_similarity(title_left: str, title_right: str):
    """Levenshtein distance turned into a similarity between 0 and 1, where 1 means identical titles.
    The distance counts the fewest single-character insertions, deletions, and substitutions that turn one title into the other, divided by the length of the longer title and subtracted from 1.
    """
    # src: https://rapidfuzz.github.io/RapidFuzz/Usage/distance/Levenshtein.html; normalized_similarity returns a value from 0 to 1.0 (1 minus the normalized distance).
    return Levenshtein.normalized_similarity(title_left, title_right)


def tfidf_cosine(vectorizer: TfidfVectorizer, left_titles: list, right_titles: list):
    """Cosine similarity between the TF-IDF vectors of each left and right title.
    The vectorizer scales every vector to length 1, so the cosine is the dot product of the two rows. Words the vectorizer never saw in training are ignored.
    """
    # Turn both title lists into TF-IDF matrices with the same vocabulary.
    matrix_left = vectorizer.transform(left_titles)
    matrix_right = vectorizer.transform(right_titles)

    # Dot product row by row.
    # src: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
    # "The cosine similarity between two vectors is their dot product when l2 norm has been applied."
    return np.asarray(matrix_left.multiply(matrix_right).sum(axis=1)).ravel()


def lexical_features(pairs: pd.DataFrame, vectorizer: TfidfVectorizer):
    """Computes the four lexical features for every pair and returns them as a table with the same index as the pairs."""
    # Clean the titles of both sides.
    left_titles, right_titles = pair_titles(pairs)

    # Compute each feature for every pair.
    features = pd.DataFrame(
        {
            "lex_word_overlap": [
                word_overlap(left, right)
                for left, right in zip(left_titles, right_titles)
            ],
            "lex_tfidf_cosine": tfidf_cosine(vectorizer, left_titles, right_titles),
            "lex_edit_similarity": [
                edit_similarity(left, right)
                for left, right in zip(left_titles, right_titles)
            ],
            "lex_length_diff": [
                length_difference(left, right)
                for left, right in zip(left_titles, right_titles)
            ],
        },
        index=pairs.index,
    )
    # Stop if a value is missing or not finite, or if the columns are not the expected four.
    if list(features.columns) != list(LEXICAL_COLUMNS):
        raise ValueError(f"unexpected lexical columns {list(features.columns)}")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("a lexical feature is missing or not finite")
    return features
