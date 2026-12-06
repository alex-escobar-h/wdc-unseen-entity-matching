from dataclasses import dataclass, field
from itertools import product


from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ent_match.config import (
    CLASSIFIER_NAMES,
    LGBM_IS_UNBALANCE,
    LGBM_MIN_CHILD_SAMPLES,
    LGBM_NUM_LEAVES,
    LOGREG_C_GRID,
    LOGREG_CLASS_WEIGHTS,
    LOGREG_MAX_ITER,
    RF_CLASS_WEIGHTS,
    RF_MIN_SAMPLES_LEAF,
)


def make_grid(hyperparameters: dict):
    """Turns {hyperparameter name: list of values} into a tuple of hyperparameter dictionaries, covering every combination.
    The first hyperparameter changes slowest and the values keep their given order, so ties in validation F1 always go to the same entry.
    """
    names = list(hyperparameters)
    return tuple(
        dict(zip(names, values)) for values in product(*hyperparameters.values())
    )


def build_logreg(params: dict, seed: int):
    """Builds standardization followed by logistic regression with the given C and class weight.
    The seed is unused: the default lbfgs solver does not use random_state."""
    # src: https://scikit-learn.org/stable/common_pitfalls.html
    # "The scikit-learn pipeline is a great way to prevent data leakage"
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=params["C"],
                    class_weight=params["class_weight"],
                    max_iter=LOGREG_MAX_ITER,
                ),
            ),
        ]
    )


def build_rf(params: dict, seed: int):
    """Builds a random forest with the given leaf size and class weight, seeded for repeatable fits.
    All other hyperparameters stay at the scikit-learn defaults; n_jobs=-1 only uses every core and does not change the fit.
    """
    # src: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
    # "The "balanced_subsample" mode is the same as "balanced" except that weights are computed based on the bootstrap sample for every tree grown."
    return RandomForestClassifier(
        min_samples_leaf=params["min_samples_leaf"],
        class_weight=params["class_weight"],
        random_state=seed,
        n_jobs=-1,
    )


def build_lgbm(params: dict, seed: int):
    from lightgbm import LGBMClassifier

    """Builds a LightGBM classifier with the given tree size, leaf size, and imbalance hyperparameter.
    deterministic and force_col_wise make repeated fits on one machine give the same model."""
    # src: https://lightgbm.readthedocs.io/en/v4.7.0/Parameters.html
    # "to avoid potential instability due to numerical issues, please set force_col_wise=true or force_row_wise=true when setting deterministic=true"
    return LGBMClassifier(
        num_leaves=params["num_leaves"],
        min_child_samples=params["min_child_samples"],
        is_unbalance=params["is_unbalance"],
        random_state=seed,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )


@dataclass(frozen=True)
class ClassifierSpec:
    """Everything the tuning loop needs to know about one classifier: its name, how to build it, its grid, which numeric hyperparameters count as being at the edge of the grid, and the lowest value a hyperparameter can take, which never counts as a lower edge."""

    name: str
    build: object
    grid: tuple
    edge_parameters: tuple
    tracks_convergence: bool
    # src: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
    # "at least `min_samples_leaf` training samples in each of the left and right branches"
    lowest_possible: dict = field(default_factory=dict)


CLASSIFIERS = {
    "logreg": ClassifierSpec(
        "logreg",
        build_logreg,
        make_grid({"C": LOGREG_C_GRID, "class_weight": LOGREG_CLASS_WEIGHTS}),
        ("C",),
        True,
    ),
    "rf": ClassifierSpec(
        "rf",
        build_rf,
        make_grid(
            {"min_samples_leaf": RF_MIN_SAMPLES_LEAF, "class_weight": RF_CLASS_WEIGHTS}
        ),
        ("min_samples_leaf",),
        False,
        {"min_samples_leaf": 1},
    ),
    "lgbm": ClassifierSpec(
        "lgbm",
        build_lgbm,
        make_grid(
            {
                "num_leaves": LGBM_NUM_LEAVES,
                "min_child_samples": LGBM_MIN_CHILD_SAMPLES,
                "is_unbalance": LGBM_IS_UNBALANCE,
            }
        ),
        ("num_leaves", "min_child_samples"),
        False,
    ),
}


def get_classifier(name: str):
    """Returns the ClassifierSpec with the given name, or raises a ValueError that lists the valid names."""
    if name not in CLASSIFIERS:
        raise ValueError(
            f"unknown classifier {name!r}; valid options are {CLASSIFIER_NAMES}"
        )
    return CLASSIFIERS[name]
