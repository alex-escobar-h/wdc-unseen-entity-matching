import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from ent_match.config import (
    CLASSIFIER_NAMES,
    CORNER_CASES,
    FAMILY_NAMES,
    SIZES,
    UNSEEN_SHARES,
)
from ent_match.reporting.figures import (
    BASELINE,
    INK_SECONDARY,
    SERIES_COLORS,
    place_legend,
)

# Colors and markers
FAMILY_COLORS = dict(zip(FAMILY_NAMES, ("#257de0", "#f47230", "#00b894", "#f2a600")))
FAMILY_MARKERS = dict(zip(FAMILY_NAMES, ("o", "s", "^", "D")))
CLASSIFIER_COLORS = dict(zip(CLASSIFIER_NAMES, SERIES_COLORS))


def plot_f1_by_unseen(f1_table, cc: int, size: str):
    fig, axes = plt.subplots(1, len(CLASSIFIER_NAMES), figsize=(10, 3.6), sharey=True)
    positions = np.arange(len(UNSEEN_SHARES))
    for ax, classifier in zip(axes, CLASSIFIER_NAMES):
        for offset, family in enumerate(FAMILY_NAMES):
            part = f1_table[
                (f1_table["classifier"] == classifier)
                & (f1_table["family"] == family)
                & (f1_table["cc"] == cc)
                & (f1_table["size"] == size)
            ].sort_values("unseen")
            if len(part) != len(UNSEEN_SHARES):
                raise ValueError(
                    f"expected {len(UNSEEN_SHARES)} rows for {classifier}, {family}, cc={cc}, size={size}; found {len(part)}"
                )
            x = positions + (offset - 1.5) * 0.08
            ax.errorbar(
                x,
                part["f1"],
                yerr=[part["f1"] - part["f1_low"], part["f1_high"] - part["f1"]],
                color=FAMILY_COLORS[family],
                marker=FAMILY_MARKERS[family],
                markersize=5,
                linewidth=1.5,
                capsize=2,
                label=family,
            )
        ax.set_xticks(positions, [f"{u}%" for u in UNSEEN_SHARES])
        ax.set_title(classifier, fontsize=10, color=INK_SECONDARY)
        ax.set_xlabel("Unseen-product share of the test set")
    axes[0].set_ylabel("Match-class F1")
    handles, names = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        names,
        frameon=False,
        ncol=len(names),
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
    )
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    return fig


def plot_gap_by_family(gap_table, cc: int, size: str):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(FAMILY_NAMES))
    width = 0.26
    for i, classifier in enumerate(CLASSIFIER_NAMES):
        part = (
            gap_table[
                (gap_table["classifier"] == classifier)
                & (gap_table["cc"] == cc)
                & (gap_table["size"] == size)
            ]
            .set_index("family")
            .loc[list(FAMILY_NAMES)]
        )
        ax.bar(
            x + (i - 1) * width,
            part["gap"],
            width * 0.9,
            yerr=[part["gap"] - part["gap_low"], part["gap_high"] - part["gap"]],
            color=CLASSIFIER_COLORS[classifier],
            error_kw={"ecolor": INK_SECONDARY, "capsize": 2, "linewidth": 1},
            label=classifier,
        )
    ax.axhline(0, color=BASELINE, linewidth=1)
    ax.set_xticks(x, FAMILY_NAMES)
    ax.set_ylabel("Generalization gap (F1 at 0% minus F1 at 100% unseen)")
    place_legend(ax)
    return fig


def plot_gap_by_development_set(gap_table, classifier: str):
    available = set(zip(gap_table["cc"], gap_table["size"]))
    missing = [
        (cc, size)
        for cc in CORNER_CASES
        for size in SIZES
        if (cc, size) not in available
    ]
    if missing:
        raise ValueError(
            f"the run lacks development sets {missing}; run all nine to draw this figure"
        )
    fig, axes = plt.subplots(1, len(FAMILY_NAMES), figsize=(12, 3.4), sharey=True)
    labels = [f"{cc}\n{size[0]}" for cc in CORNER_CASES for size in SIZES]
    x = np.arange(len(labels))
    for ax, family in zip(axes, FAMILY_NAMES):
        part = gap_table[
            (gap_table["classifier"] == classifier) & (gap_table["family"] == family)
        ].set_index(["cc", "size"])
        rows = [part.loc[(cc, size)] for cc in CORNER_CASES for size in SIZES]
        gap = np.array([r["gap"] for r in rows])
        low = np.array([r["gap_low"] for r in rows])
        high = np.array([r["gap_high"] for r in rows])
        ax.bar(
            x,
            gap,
            0.7,
            yerr=[gap - low, high - gap],
            color=FAMILY_COLORS[family],
            error_kw={"ecolor": INK_SECONDARY, "capsize": 2, "linewidth": 1},
        )
        ax.axhline(0, color=BASELINE, linewidth=1)
        ax.set_xticks(x, labels, fontsize=7)
        ax.set_title(family, fontsize=10, color=INK_SECONDARY)
        ax.set_xlabel(
            "Corner-case share (%),\ndevelopment set size (s/m/l)", fontsize=8
        )
    axes[0].set_ylabel("Generalization gap")
    return fig


def plot_confusion(table):
    tp = int(((table["pred"] == 1) & (table["label"] == 1)).sum())
    fp = int(((table["pred"] == 1) & (table["label"] == 0)).sum())
    fn = int(((table["pred"] == 0) & (table["label"] == 1)).sum())
    tn = int(((table["pred"] == 0) & (table["label"] == 0)).sum())
    counts = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.imshow(counts, cmap="Blues")
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{counts[i, j]:,}",
                ha="center",
                va="center",
                color="white" if counts[i, j] > counts.max() / 2 else "#191919",
            )
    ax.set_xticks([0, 1], ["non-match", "match"])
    ax.set_yticks([0, 1], ["non-match", "match"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    return fig


def plot_precision_recall(tables: dict):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.grid(True, axis="both")
    for (label, table), color in zip(tables.items(), SERIES_COLORS + ("#f2a600",)):
        precision, recall, _ = precision_recall_curve(table["label"], table["score"])
        ax.plot(recall, precision, color=color, linewidth=1.6, label=label)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    place_legend(ax)
    return fig
