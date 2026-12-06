import json
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from ent_match.evaluation.metrics import f1_of


@dataclass
class TuningResult:
    """The fitted model with the best validation F1, its hyperparameters and F1, whether it sits at the edge of the grid, whether its fit converged (logistic regression only), and the table of every grid entry."""

    model: object
    best_params: dict
    best_val_f1: float
    best_at_grid_edge: bool
    converged: object
    grid_table: pd.DataFrame


def at_grid_edge(spec, best_params: dict):
    """True when a numeric hyperparameter of the best entry is the smallest or largest value in the grid, which would mean the best value may lie outside the grid.
    Only hyperparameters with at least three values are checked, and a smallest value that the hyperparameter cannot go below (lowest_possible) is not an edge.
    """
    for name in spec.edge_parameters:
        values = sorted({params[name] for params in spec.grid})
        if len(values) < 3:
            continue
        at_lower_edge = best_params[name] == values[0] and values[
            0
        ] != spec.lowest_possible.get(name)
        at_upper_edge = best_params[name] == values[-1]
        if at_lower_edge or at_upper_edge:
            return True
    return False


def select_on_validation(spec, x_train, y_train, x_valid, y_valid, seed: int):
    """Fits one model per grid entry on the training data, scores each on the validation data, and keeps the best one.
    Ties go to the first entry in the grid. For logistic regression each fit runs inside a warning recorder, and converged means that fit raised no ConvergenceWarning.
    """
    best = None
    rows = []
    for params in spec.grid:

        # fit one model, recording any ConvergenceWarning.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = spec.build(params, seed)
            model.fit(x_train, y_train)
        converged = None
        if spec.tracks_convergence:
            converged = not any(
                issubclass(warning.category, ConvergenceWarning) for warning in caught
            )

        # validation F1 of the predicted labels.
        val_f1 = f1_of(y_valid, model.predict(x_valid))
        rows.append(
            {"params": json.dumps(params), "val_f1": val_f1, "converged": converged}
        )

        # keep the first entry with the highest F1 (strictly greater replaces, so ties keep the earlier entry).
        if best is None or val_f1 > best["val_f1"]:
            best = {
                "model": model,
                "params": params,
                "val_f1": val_f1,
                "converged": converged,
            }
    #
    # collect the result with the grid-edge flag.
    return TuningResult(
        model=best["model"],
        best_params=best["params"],
        best_val_f1=best["val_f1"],
        best_at_grid_edge=at_grid_edge(spec, best["params"]),
        converged=best["converged"],
        grid_table=pd.DataFrame(rows),
    )


def ranking_scores(model, features):
    """Returns the model's score for the match class of every row, used only to rank pairs (not as a probability)."""
    return model.predict_proba(features)[:, 1]
