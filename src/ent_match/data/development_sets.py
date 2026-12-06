from dataclasses import dataclass

from ent_match.config import CORNER_CASES, RAW_DIR, SIZES, TEST_PART, UNSEEN_SHARES


def check_choice(label: str, value, valid: tuple):
    """Stop early, naming the valid options, when a value is not one the benchmark has."""
    if value not in valid:
        raise ValueError(f"unknown {label} {value!r}; valid options are {valid}")


@dataclass(frozen=True)
class DevelopmentSet:
    cc: int
    size: str

    def __post_init__(self):
        """Reject a corner-case share or size that the benchmark does not have."""
        check_choice("corner-case share", self.cc, CORNER_CASES)
        check_choice("size", self.size, SIZES)


def all_development_sets():
    """List the 9 development sets in a fixed order, corner-case share first, then size."""
    return [DevelopmentSet(cc, size) for cc in CORNER_CASES for size in SIZES]


def file_name(cc: int, part: str, unseen: int = 0):
    """Build the raw file name for one corner-case share, one part, and one unseen share."""
    # check the corner-case share and the unseen share.
    check_choice("corner-case share", cc, CORNER_CASES)
    check_choice("unseen share", unseen, UNSEEN_SHARES)

    # build the name; the random share is 100 minus the corner-case share.
    return f"wdcproducts{cc}cc{100 - cc}rnd{unseen:03d}un_{part}.json.gz"


def raw_path(cc: int, part: str, unseen: int = 0):
    """Build the full path of a raw file, which sits in the folder named after its corner-case share."""
    return RAW_DIR / f"{cc}pair" / file_name(cc, part, unseen)


def train_path(development_set: DevelopmentSet):
    """Path of the training file; training files exist only with 0% unseen."""
    return raw_path(development_set.cc, f"train_{development_set.size}")


def valid_path(development_set: DevelopmentSet):
    """Path of the validation file; validation files exist only with 0% unseen."""
    return raw_path(development_set.cc, f"valid_{development_set.size}")


def path_to_test_set(cc: int, unseen: int):
    """Path of one test file; the three test files per corner-case share are shared by all sizes."""
    return raw_path(cc, TEST_PART, unseen)
