import matplotlib.pyplot as plt
import numpy as np

from ent_match.config import CORNER_CASES, FIGURES_DIR, SIZES, UNSEEN_SHARES
from ent_match.data.audit import pairs_per_product

# Color
SERIES_COLORS = ("#257de0", "#f47230", "#00b894")
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "text.color": INK,
        "axes.labelcolor": INK_SECONDARY,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "axes.edgecolor": BASELINE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "axes.axisbelow": True,
        "figure.dpi": 110,
    }
)


def save_figure(fig, name: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight")
    return path


def place_legend(ax, handles_title: str = ""):
    legend = ax.legend(
        title=handles_title or None,
        frameon=False,
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
    )
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)


def plot_class_balance(audit):
    # One row per configuration with the three match rates.
    labels = [f"CC{cc}\n{size}" for cc in CORNER_CASES for size in SIZES]
    rates = {}
    for split in ("train", "valid", "test0"):
        part = (
            audit[audit["split"] == split].set_index(["cc", "size"])["match_share"]
            * 100
        )
        rates[split] = [part[(cc, size)] for cc in CORNER_CASES for size in SIZES]

    # Three bars per configuration, in the fixed order train, validation, test.
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(labels))
    width = 0.26
    names = {"train": "Training", "valid": "Validation", "test0": "Test"}
    for i, split in enumerate(("train", "valid", "test0")):
        ax.bar(
            x + (i - 1) * width,
            rates[split],
            width * 0.9,
            color=SERIES_COLORS[i],
            label=names[split],
        )
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Match rate (% of pairs)")
    ax.set_xlabel("Training configuration (corner-case share, development size)")
    place_legend(ax)
    return fig


def plot_overlap(audit):
    # keep the test rows and compute the share of the pairs in each file.
    tests = audit[audit["split"].str.startswith("test")].copy()
    tests["unseen"] = tests["split"].str.replace("test", "").astype(int)
    tests["share"] = tests["pairs_touching_shared_offer"] / tests["pairs"] * 100

    # one panel per corner-case share; bars grouped by size, colored by unseen share.
    fig, axes = plt.subplots(1, len(CORNER_CASES), figsize=(9, 3.6), sharey=True)
    width = 0.26
    x = np.arange(len(SIZES))
    for ax, cc in zip(axes, CORNER_CASES):
        for i, unseen in enumerate(UNSEEN_SHARES):
            part = tests[(tests["cc"] == cc) & (tests["unseen"] == unseen)].set_index(
                "size"
            )["share"]
            ax.bar(
                x + (i - 1) * width,
                [part[size] for size in SIZES],
                width * 0.9,
                color=SERIES_COLORS[i],
                label=f"{unseen}% unseen",
            )
        ax.set_xticks(x, SIZES, fontsize=8)
        ax.set_title(f"CC{cc}", fontsize=9, color=INK_SECONDARY)
    axes[0].set_ylabel("Test pairs touching a development offer (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        frameon=False,
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(0.07, 0.94),
    )
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    return fig


def plot_pairs_per_product(test_sets: dict):
    # count pairs per product in each file and pool the counts.
    counts = np.concatenate(
        [pairs_per_product(frame).to_numpy() for frame in test_sets.values()]
    )

    # one bar per integer count.
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bins = np.arange(counts.min(), counts.max() + 2) - 0.5
    ax.hist(counts, bins=bins, color=SERIES_COLORS[0], rwidth=0.85)
    ax.set_xlabel("Pairs touching a product")
    ax.set_ylabel(f"Products (n = {len(counts):,} over {len(test_sets)} test files)")
    return fig
