import time
from pathlib import Path

import pandas as pd

from ent_match.config import RUNS_DIR
from ent_match.experiments import schema

# File name of each table inside a run folder.
FILE_NAMES = {
    "selection": "selection.csv",
    "grid": "grid.csv",
    "test_pairs": "test_pairs.csv.gz",
    "predictions": "predictions.csv.gz",
    "timings": "timings.csv",
}
COLUMNS = {
    "selection": schema.SELECTION_COLUMNS,
    "grid": schema.GRID_COLUMNS,
    "test_pairs": schema.TEST_PAIR_COLUMNS,
    "predictions": schema.PREDICTION_COLUMNS,
    "timings": schema.TIMING_COLUMNS,
}


def new_run_dir(tag: str):
    run_dir = RUNS_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def latest_run():
    folders = sorted(path for path in RUNS_DIR.iterdir() if path.is_dir())
    if not folders:
        raise FileNotFoundError(f"no run folders in {RUNS_DIR}")
    return folders[-1]


class RunStore:
    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)

    def path_of(self, table_name: str):
        return self.run_dir / FILE_NAMES[table_name]

    def append(self, table_name: str, table: pd.DataFrame):
        columns = list(COLUMNS[table_name])
        if list(table.columns) != columns:
            raise ValueError(
                f"{table_name} columns {list(table.columns)} differ from the schema {columns}"
            )
        path = self.path_of(table_name)
        table.to_csv(path, mode="a", header=not path.exists(), index=False)

    def read(self, table_name: str):
        return pd.read_csv(
            self.path_of(table_name), dtype=schema.READ_TYPES[table_name]
        )
