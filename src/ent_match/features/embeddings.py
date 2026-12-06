# Module: sentence embeddings of titles (frozen MiniLM), their on-disk cache, and the embedding features of a pair.
# In: {offer id: cleaned title} and a pair table. Out: an EmbeddingStore and 769 embedding features per pair.
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ent_match.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
)


class EmbeddingStore:
    """Holds one unit-length vector per offer, the seconds it took to compute them, and a lookup from offer id to row."""

    def __init__(self, offer_ids: np.ndarray, vectors: np.ndarray, seconds: float):
        self.offer_ids = offer_ids
        self.vectors = vectors
        self.seconds = seconds
        self.row_of = {int(offer_id): row for row, offer_id in enumerate(offer_ids)}

    def vectors_for(self, offer_ids):
        """Returns the vectors of the given offers in the given order.
        Raises a KeyError that lists every offer id the store does not have."""
        missing = sorted({int(i) for i in offer_ids if int(i) not in self.row_of})
        if missing:
            raise KeyError(
                f"{len(missing)} offers have no embedding, for example {missing[:5]}"
            )
        return self.vectors[[self.row_of[int(i)] for i in offer_ids]]


def cache_key(offer_titles: dict):
    """Builds the key that says which model and which titles a cache file belongs to: the model name plus a SHA-256 digest of the sorted (offer id, title) items.
    Any change in the model or in a single title gives a different key."""
    # src: https://docs.python.org/3/library/hashlib.html (sha256 over bytes, hexdigest)
    digest = hashlib.sha256()
    for offer_id in sorted(offer_titles):
        digest.update(f"{offer_id}\t{offer_titles[offer_id]}\n".encode("utf-8"))
    return f"{EMBEDDING_MODEL}:{digest.hexdigest()}"


def load_encoder():
    """Loads the sentence-transformers model on the configured device (CPU)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, device=EMBEDDING_DEVICE)


def build_embedding_store(offer_titles: dict, encoder):
    """Encodes every offer title with the given encoder and returns an EmbeddingStore that also records the seconds spent.
    Raises a ValueError if the vectors do not have 384 numbers or are not unit length.
    """

    # Fix the offer order and collect the titles.
    offer_ids = np.array(sorted(offer_titles), dtype=np.int64)
    titles = [offer_titles[int(offer_id)] for offer_id in offer_ids]

    # encode with the clock running.
    start = time.perf_counter()

    # src: https://sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html
    # normalize_embeddings: "Whether to normalize returned vectors to have length 1."
    vectors = encoder.encode(
        titles,
        batch_size=EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    seconds = time.perf_counter() - start

    # stop if the vectors are not what the features expect.
    if vectors.shape != (len(titles), EMBEDDING_DIM):
        raise ValueError(
            f"expected vectors of shape {(len(titles), EMBEDDING_DIM)}, got {vectors.shape}"
        )
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3):
        raise ValueError("embedding vectors are not unit length")
    return EmbeddingStore(offer_ids, vectors, seconds)


def load_or_build_store(offer_titles: dict, cache_path: Path, get_encoder):

    # Check if the key says which model and which titles the cache must have been built from.
    key = cache_key(offer_titles)

    # reuse the cache if its key matches.
    if cache_path.exists():
        with np.load(cache_path) as saved:
            if "key" in saved.files and str(saved["key"]) == key:
                return EmbeddingStore(
                    saved["offer_ids"], saved["vectors"], float(saved["seconds"])
                )
    # build the store and save it with its key.
    store = build_embedding_store(offer_titles, get_encoder())
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        offer_ids=store.offer_ids,
        vectors=store.vectors,
        seconds=store.seconds,
        key=key,
    )
    return store


def embedding_features(pairs: pd.DataFrame, store: EmbeddingStore):
    """Builds the 769 embedding features of every pair: the cosine of the two vectors, their element-wise absolute difference (384), and their element-wise product (384).
    The vectors have length 1, so the cosine is the sum of the product."""

    left = store.vectors_for(pairs["id_left"])
    right = store.vectors_for(pairs["id_right"])

    product = left * right
    cosine = product.sum(axis=1, keepdims=True)
    absolute_difference = np.abs(left - right)

    # name the columns and keep the index of the pairs.
    columns = (
        ["emb_cosine"]
        + [f"emb_absdiff_{i}" for i in range(EMBEDDING_DIM)]
        + [f"emb_prod_{i}" for i in range(EMBEDDING_DIM)]
    )
    return pd.DataFrame(
        np.hstack([cosine, absolute_difference, product]),
        columns=columns,
        index=pairs.index,
    )
