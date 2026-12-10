from collections import defaultdict

import numpy as np
from scipy.stats import pearsonr, spearmanr


def regression_metrics(truth, scores):
    y, p = np.asarray(truth, dtype=float), np.asarray(scores, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError("Expected nonempty equally sized 1D targets and predictions")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("Nonfinite targets or predictions")
    # Averaging a constant over different speech counts can introduce last-bit variation.
    # It does not make a constant baseline's correlation mathematically defined.
    correlation_ok = len(y) > 1 and np.ptp(y) > 1e-12 and np.ptp(p) > 1e-12
    return {
        "n": len(y),
        "mae": float(np.abs(y - p).mean()),
        "mse": float(np.square(y - p).mean()),
        "rmse": float(np.sqrt(np.square(y - p).mean())),
        "pearson_r": float(pearsonr(y, p).statistic) if correlation_ok else None,
        "spearman_rho": float(spearmanr(y, p).statistic) if correlation_ok else None,
    }


def metrics(rows, scores):
    by_person = defaultdict(list)
    for r, p in zip(rows, scores, strict=True):
        by_person[r["politician_id"]].append((r["target"], float(p)))
    return {
        "speech": regression_metrics([r["target"] for r in rows], scores),
        "politician_mean": regression_metrics(
            [v[0][0] for v in by_person.values()],
            [np.mean([x[1] for x in v]) for v in by_person.values()],
        ),
        "correlation_note": "null when target or prediction range is <= 1e-12; not zero",
    }
