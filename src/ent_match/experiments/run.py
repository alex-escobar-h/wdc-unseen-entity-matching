import argparse

from ent_match.config import CLASSIFIER_NAMES, CORNER_CASES, FAMILY_NAMES, SEED, SIZES
from ent_match.data.development_sets import DevelopmentSet, all_development_sets
from ent_match.experiments.runner import RunSettings, run_experiment


def parse_development_sets(text: str):
    if text == "all":
        return tuple(all_development_sets())
    development_sets = []
    for item in text.split(","):
        cc, size = item.split(":")
        development_sets.append(DevelopmentSet(int(cc), size))
    return tuple(development_sets)


def parse_names(text: str, valid: tuple, label: str):
    if text == "all":
        return tuple(valid)
    names = tuple(text.split(","))
    for name in names:
        if name not in valid:
            raise ValueError(f"unknown {label} {name!r}; valid options are {valid}")
    return names


def main():
    parser = argparse.ArgumentParser(description="Run the entity-matching experiment.")
    parser.add_argument(
        "--development-sets",
        default="all",
        help=f"'all' or cc:size pairs, cc in {CORNER_CASES}, size in {SIZES}",
    )
    parser.add_argument(
        "--families", default="all", help=f"'all' or a comma list of {FAMILY_NAMES}"
    )
    parser.add_argument(
        "--classifiers",
        default="all",
        help=f"'all' or a comma list of {CLASSIFIER_NAMES}",
    )
    parser.add_argument("--tag", default="run")
    parser.add_argument("--seed", type=int, default=SEED)
    options = parser.parse_args()
    settings = RunSettings(
        development_sets=parse_development_sets(options.development_sets),
        families=parse_names(options.families, FAMILY_NAMES, "family"),
        classifiers=parse_names(options.classifiers, CLASSIFIER_NAMES, "classifier"),
        seed=options.seed,
        tag=options.tag,
    )
    print(f"run folder: {run_experiment(settings)}")


if __name__ == "__main__":
    main()
