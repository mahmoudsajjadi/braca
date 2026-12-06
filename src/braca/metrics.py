"""Evaluation and uncertainty summaries."""
from __future__ import annotations

import numpy as np
from scipy import stats


def auc(y_true, score) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_true, score))


def rel_error(A, B) -> float:
    return float(np.linalg.norm(A - B) / max(np.linalg.norm(B), 1e-12))


def summarize(x, conf: float = 0.95) -> dict:
    """Mean, SD and a t-based confidence interval over independent seeds."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return {"n": 0}
    mean, sd = float(x.mean()), float(x.std(ddof=1)) if n > 1 else 0.0
    h = float(stats.t.ppf(0.5 + conf / 2, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "sd": sd, "ci_low": mean - h, "ci_high": mean + h,
            "median": float(np.median(x)), "min": float(x.min()), "max": float(x.max())}


def paired(a, b, conf: float = 0.95) -> dict:
    """Paired comparison a - b over matched seeds: mean difference, t-CI, Cohen's d_z,
    Wilcoxon signed-rank p-value (two-sided) and win/tie/loss counts."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    s = summarize(d, conf)
    sd = s.get("sd", 0.0)
    s["cohen_dz"] = float(s["mean"] / sd) if sd > 0 else float("nan")
    try:
        s["wilcoxon_p"] = float(stats.wilcoxon(d, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        s["wilcoxon_p"] = float("nan")
    s["wins"], s["ties"], s["losses"] = int(np.sum(d > 0)), int(np.sum(d == 0)), int(np.sum(d < 0))
    return s


def bootstrap_ci(x, stat=np.mean, n_boot: int = 10000, conf: float = 0.95, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    bs = np.array([stat(rng.choice(x, len(x))) for _ in range(n_boot)])
    return float(np.percentile(bs, 50 * (1 - conf))), float(np.percentile(bs, 50 * (1 + conf)))
