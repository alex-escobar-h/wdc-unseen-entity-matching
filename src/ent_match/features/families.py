import numpy as np
import pandas as pd

from ent_match.config import EMBEDDING_DIM, FAMILY_NAMES
from ent_match.features.embeddings import EmbeddingStore, embedding_features
from ent_match.features.identifiers import IDENTIFIER_COLUMNS, identifier_features
from ent_match.features.lexical import LEXICAL_COLUMNS, fit_tfidf, lexical_features


def check_features(features: pd.DataFrame, pairs: pd.DataFrame, column_count: int):
    """Stops the run when a feature table does not line up with its pairs: a different index, the wrong number of columns, or a missing or infinite value."""
    if not features.index.equals(pairs.index):
        raise ValueError("feature rows do not match the pair rows")
    if features.shape[1] != column_count:
        raise ValueError(
            f"expected {column_count} feature columns, got {features.shape[1]}"
        )
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("a feature is missing or not finite")


class FeatureFamily:
    """Base class: fit(train_pairs) learns whatever the family needs from training pairs, and transform(pairs) returns the checked feature table."""

    name = ""
    column_count = 0

    def fit(self, train_pairs: pd.DataFrame):
        """Learns from the training pairs (most families learn nothing) and returns the family."""
        return self

    def compute(self, pairs: pd.DataFrame):
        """Computes the feature table; each family defines this."""
        raise NotImplementedError

    def transform(self, pairs: pd.DataFrame):
        """Computes the features of the pairs and checks them before returning."""
        features = self.compute(pairs)
        check_features(features, pairs, self.column_count)
        return features


class LexicalFamily(FeatureFamily):
    """The four lexical features; the TF-IDF vectorizer is fitted on training offers only."""

    name = "lexical"
    column_count = len(LEXICAL_COLUMNS)

    def fit(self, train_pairs: pd.DataFrame):
        self.vectorizer = fit_tfidf(train_pairs)
        return self

    def compute(self, pairs: pd.DataFrame):
        return lexical_features(pairs, self.vectorizer)


class EmbeddingFamily(FeatureFamily):
    """The 769 embedding features, read from an EmbeddingStore."""

    name = "embedding"
    column_count = 1 + 2 * EMBEDDING_DIM

    def __init__(self, store: EmbeddingStore):
        self.store = store

    def compute(self, pairs: pd.DataFrame):
        return embedding_features(pairs, self.store)


class IdentifierFamily(FeatureFamily):
    """The six identifier features; nothing is learned from training data."""

    name = "identifier"
    column_count = len(IDENTIFIER_COLUMNS)

    def compute(self, pairs: pd.DataFrame):
        return identifier_features(pairs)


class HybridFamily(FeatureFamily):
    """The lexical, embedding, and identifier features side by side (779 columns)."""

    name = "hybrid"
    column_count = (
        len(LEXICAL_COLUMNS) + 1 + 2 * EMBEDDING_DIM + len(IDENTIFIER_COLUMNS)
    )

    def __init__(self, store: EmbeddingStore):
        self.parts = [LexicalFamily(), EmbeddingFamily(store), IdentifierFamily()]

    def fit(self, train_pairs: pd.DataFrame):
        for part in self.parts:
            part.fit(train_pairs)
        return self

    def compute(self, pairs: pd.DataFrame):
        features = pd.concat([part.compute(pairs) for part in self.parts], axis=1)
        if features.columns.duplicated().any():
            raise ValueError(
                "two parts of the hybrid family have a column with the same name"
            )
        return features


def make_family(name: str, store: EmbeddingStore = None):
    """Builds the feature family with the given name.
    Raises a ValueError for an unknown name, or when the embedding or hybrid family is asked for without an embedding store.
    """
    if name not in FAMILY_NAMES:
        raise ValueError(
            f"unknown feature family {name!r}; valid options are {FAMILY_NAMES}"
        )
    if name in ("embedding", "hybrid") and store is None:
        raise ValueError(f"the {name} family needs an embedding store")
    if name == "lexical":
        return LexicalFamily()
    if name == "embedding":
        return EmbeddingFamily(store)
    if name == "identifier":
        return IdentifierFamily()
    return HybridFamily(store)
