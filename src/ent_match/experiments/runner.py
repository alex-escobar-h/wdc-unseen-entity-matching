import time
from dataclasses import dataclass

import pandas as pd

from ent_match.config import (
    CLASSIFIER_NAMES,
    FAMILY_NAMES,
    SEED,
    UNSEEN_SHARES,
    EMBEDDING_CACHE_PATH,
)
from ent_match.data.loader import load_all_splits, load_all_tests
from ent_match.data.development_sets import DevelopmentSet
from ent_match.experiments import schema
from ent_match.experiments.store import RunStore, new_run_dir
from ent_match.features.embeddings import load_encoder, load_or_build_store
from ent_match.features.families import make_family
from ent_match.features.identifiers import has_code
from ent_match.features.text import clean_title, collect_offer_titles
from ent_match.models.classifiers import get_classifier
from ent_match.models.tuning import ranking_scores, select_on_validation


@dataclass(frozen=True)
class RunSettings:

    development_sets: tuple
    families: tuple = FAMILY_NAMES
    classifiers: tuple = CLASSIFIER_NAMES
    seed: int = SEED
    tag: str = "run"


def test_pair_table(tests: dict):

    parts = []
    for (cc, unseen), pairs in sorted(tests.items()):
        part = pd.DataFrame(
            {
                "cc": cc,
                "unseen": unseen,
                "pair_index": pairs["pair_index"].to_numpy(),
                "pair_id": pairs["pair_id"].to_numpy(),
                "id_left": pairs["id_left"].to_numpy(),
                "id_right": pairs["id_right"].to_numpy(),
                "title_left": pairs["title_left"].to_numpy(),
                "title_right": pairs["title_right"].to_numpy(),
                "cluster_id_left": pairs["cluster_id_left"].to_numpy(),
                "cluster_id_right": pairs["cluster_id_right"].to_numpy(),
                "label": pairs["label"].to_numpy(),
                "is_hard_negative": pairs["is_hard_negative"].astype(bool).to_numpy(),
                "has_code_left": [
                    has_code(clean_title(t)) for t in pairs["title_left"]
                ],
                "has_code_right": [
                    has_code(clean_title(t)) for t in pairs["title_right"]
                ],
            }
        )
        parts.append(part)
    return pd.concat(parts, ignore_index=True)[list(schema.TEST_PAIR_COLUMNS)]


def run_development_set(
    development_set: DevelopmentSet,
    family_name: str,
    classifier_name: str,
    bundle,
    family,
    seed: int,
    store: RunStore,
):

    spec = get_classifier(classifier_name)
    # feature tables of training, validation, and the three test sets (the family was fitted on the training pairs).
    x_train = family.transform(bundle.train).to_numpy(dtype=float)
    x_valid = family.transform(bundle.valid).to_numpy(dtype=float)
    y_train = bundle.train["label"].to_numpy()
    y_valid = bundle.valid["label"].to_numpy()
    # choose the hyperparameters on validation F1 and time the whole search.
    started = time.perf_counter()
    result = select_on_validation(spec, x_train, y_train, x_valid, y_valid, seed)
    fit_seconds = time.perf_counter() - started
    key = {
        "classifier": classifier_name,
        "family": family_name,
        "cc": development_set.cc,
        "size": development_set.size,
    }
    # predictions on each test set, with ranking scores.
    prediction_parts = []
    for unseen in UNSEEN_SHARES:
        pairs = bundle.tests[unseen]
        x_test = family.transform(pairs).to_numpy(dtype=float)
        prediction_parts.append(
            pd.DataFrame(
                {
                    **key,
                    "unseen": unseen,
                    "pair_index": pairs["pair_index"].to_numpy(),
                    "pred": result.model.predict(x_test).astype(int),
                    "score": ranking_scores(result.model, x_test),
                }
            )
        )
    # append the three tables.
    selection = pd.DataFrame(
        [
            {
                **key,
                "best_params": schema.params_to_json(result.best_params),
                "val_f1": result.best_val_f1,
                "best_at_grid_edge": result.best_at_grid_edge,
                "converged": result.converged,
                "n_features": x_train.shape[1],
                "fit_seconds": fit_seconds,
            }
        ]
    )[list(schema.SELECTION_COLUMNS)]
    grid = result.grid_table.assign(**key)[list(schema.GRID_COLUMNS)]
    predictions = pd.concat(prediction_parts, ignore_index=True)[
        list(schema.PREDICTION_COLUMNS)
    ]
    store.append("selection", selection)
    store.append("grid", grid)
    store.append("predictions", predictions)


def run_experiment(
    settings: RunSettings, get_encoder=load_encoder, cache_path=EMBEDDING_CACHE_PATH
):
    """Runs every requested development set, family, and classifier, and returns the run folder.
    Any problem raises and stops the run; rows already appended stay in the folder."""
    # load all splits and test sets, so the embedding cache key does not depend on which development sets were requested.
    all_splits = load_all_splits()
    tests = load_all_tests()
    frames = [
        frame
        for bundle in all_splits.values()
        for frame in (bundle.train, bundle.valid)
    ] + list(tests.values())
    offer_titles = collect_offer_titles(frames)
    # embeddings, from the cache when its key matches.
    embedding_store = load_or_build_store(offer_titles, cache_path, get_encoder)
    # create the run folder and save the test-pair table and the embedding timing.
    store = RunStore(new_run_dir(settings.tag))
    store.append("test_pairs", test_pair_table(tests))
    store.append(
        "timings",
        pd.DataFrame(
            [
                {
                    "stage": "embedding_extraction",
                    "seconds": embedding_store.seconds,
                    "n_offers": len(embedding_store.offer_ids),
                }
            ]
        )[list(schema.TIMING_COLUMNS)],
    )
    # one fitted family per (development set, family), shared by all classifiers.
    for development_set in settings.development_sets:
        bundle = all_splits[development_set]
        for family_name in settings.families:
            family = make_family(family_name, embedding_store).fit(bundle.train)
            for classifier_name in settings.classifiers:
                run_development_set(
                    development_set,
                    family_name,
                    classifier_name,
                    bundle,
                    family,
                    settings.seed,
                    store,
                )
                print(
                    f"done: cc={development_set.cc} size={development_set.size} family={family_name} classifier={classifier_name}",
                    flush=True,
                )
    return store.run_dir
