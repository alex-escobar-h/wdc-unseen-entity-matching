import numpy as np


def f1_from_counts(tp, fp, fn):
    """Match-class F1 from true positives, false positives, and false negatives, as 2TP / (2TP + FP + FN).
    Works on single numbers or on arrays of counts (one value per bootstrap sample), and gives 0.0 where all three counts are zero.
    """
    # src: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html; "F1 is by default calculated as 0.0 when there are no true positives, false negatives, or false positives."
    tp, fp, fn = (np.asarray(count, dtype=float) for count in (tp, fp, fn))
    denominator = 2 * tp + fp + fn
    f1 = np.where(
        denominator > 0, 2 * tp / np.where(denominator > 0, denominator, 1.0), 0.0
    )
    return float(f1) if f1.ndim == 0 else f1


def confusion_counts(y_true, y_pred):
    """Counts true positives, false positives, false negatives, and true negatives for labels that are 0 or 1."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    return {
        "tp": int((y_true & y_pred).sum()),
        "fp": int((~y_true & y_pred).sum()),
        "fn": int((y_true & ~y_pred).sum()),
        "tn": int((~y_true & ~y_pred).sum()),
    }


def f1_of(y_true, y_pred):
    """Match-class F1 of predicted labels against true labels."""
    counts = confusion_counts(y_true, y_pred)
    return f1_from_counts(counts["tp"], counts["fp"], counts["fn"])
