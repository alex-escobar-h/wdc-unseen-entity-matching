def format_f1(f1_table, cc: int, size: str):
    part = f1_table[(f1_table["cc"] == cc) & (f1_table["size"] == size)].copy()
    part["F1 [95% confidence interval]"] = part.apply(
        lambda r: f"{r['f1']:.3f} [{r['f1_low']:.3f}, {r['f1_high']:.3f}]", axis=1
    )
    wide = part.pivot(
        index=["classifier", "family"],
        columns="unseen",
        values="F1 [95% confidence interval]",
    )
    wide.columns = [f"{u}%-unseen" for u in wide.columns]
    return wide.reset_index()


def format_gap(gap_table, cc: int, size: str):
    part = gap_table[(gap_table["cc"] == cc) & (gap_table["size"] == size)].copy()
    part["generalization gap [95% confidence interval]"] = part.apply(
        lambda r: f"{r['gap']:.3f} [{r['gap_low']:.3f}, {r['gap_high']:.3f}]", axis=1
    )
    part["F1 at 0%"] = part["f1_unseen_0"].round(3)
    part["F1 at 100%"] = part["f1_unseen_100"].round(3)
    return part[
        [
            "classifier",
            "family",
            "F1 at 0%",
            "F1 at 100%",
            "generalization gap [95% confidence interval]",
        ]
    ].reset_index(drop=True)


def format_width(width_table):
    grouped = width_table.groupby(["classifier", "family"])[
        ["product_width", "pair_width"]
    ].mean()
    grouped["pair / product"] = grouped["pair_width"] / grouped["product_width"]
    return grouped.round(3).reset_index()


def format_selection_flags(flags):
    return flags.reset_index(drop=True)


def format_timings(timings, selection):
    tuning = (
        selection.groupby(["classifier", "family"])["fit_seconds"]
        .mean()
        .round(2)
        .reset_index(name="mean tuning seconds")
    )
    embedding = timings[timings["stage"] == "embedding_extraction"].reset_index(
        drop=True
    )
    return embedding, tuning


def format_error_rates(rates_by_kind, rates_by_code):
    return rates_by_kind.round(3), rates_by_code.round(3)


def format_mistakes(mistakes):
    return mistakes.assign(score=mistakes["score"].round(3)).reset_index(drop=True)
