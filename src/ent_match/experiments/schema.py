import json

# Column order of each saved table. Every table has one row per observation.
SELECTION_COLUMNS = (
    "classifier",
    "family",
    "cc",
    "size",
    "best_params",
    "val_f1",
    "best_at_grid_edge",
    "converged",
    "n_features",
    "fit_seconds",
)
GRID_COLUMNS = ("classifier", "family", "cc", "size", "params", "val_f1", "converged")
TEST_PAIR_COLUMNS = (
    "cc",
    "unseen",
    "pair_index",
    "pair_id",
    "id_left",
    "id_right",
    "title_left",
    "title_right",
    "cluster_id_left",
    "cluster_id_right",
    "label",
    "is_hard_negative",
    "has_code_left",
    "has_code_right",
)
PREDICTION_COLUMNS = (
    "classifier",
    "family",
    "cc",
    "size",
    "unseen",
    "pair_index",
    "pred",
    "score",
)
TIMING_COLUMNS = ("stage", "seconds", "n_offers")

# Types used when a table is read back; converged stays empty for random forest and LightGBM, so it is a nullable boolean.
READ_TYPES = {
    "selection": {
        "best_at_grid_edge": "bool",
        "converged": "boolean",
        "size": "str",
        "classifier": "str",
        "family": "str",
    },
    "grid": {
        "converged": "boolean",
        "size": "str",
        "classifier": "str",
        "family": "str",
    },
    "test_pairs": {
        "label": "int64",
        "is_hard_negative": "bool",
        "has_code_left": "bool",
        "has_code_right": "bool",
    },
    "predictions": {
        "pred": "int64",
        "size": "str",
        "classifier": "str",
        "family": "str",
    },
    "timings": {"stage": "str"},
}


def params_to_json(params: dict):
    return json.dumps(params)


def params_from_json(text: str):
    return json.loads(text)
