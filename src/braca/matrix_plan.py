"""Exact one-matrix search under a supplied additive error objective."""
from __future__ import annotations

import numpy as np

from .qbraca import base_unit_bytes


def _series(data, key, count, *, optional=False):
    if key not in data and optional:
        return None
    values = np.asarray(data.get(key), dtype=float)
    if values.shape != (count,) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{key} requires {count} finite nonnegative entries")
    return values


def _cost(m, n, bits):
    if bits == 16:
        return 2 * (m + n)
    if bits == 32 or 2 <= bits <= 8:
        return base_unit_bytes(m, n, bits)
    raise ValueError("precision must be 2 to 8, 16, or 32 bits")


def plan_matrix(data):
    """Optimize modeled squared base error minus supplied adapter gains.

    The layout uses factors only. Gains are marginal reductions of squared error
    and the factor estimates apply to the same nested SVD truncations.
    """
    if not isinstance(data, dict):
        raise ValueError("matrix plan must be a JSON object")
    m, n, budget, qb, qa = (data.get(key) for key in
                            ("rows", "columns", "budget_bytes", "base_bits", "adapter_bits"))
    if any(type(x) is not int for x in (m, n, budget, qb, qa)) or min(m, n) < 1 or budget < 0:
        raise ValueError("dimensions, precision and budget must be integers, with positive dimensions")
    p = min(m, n)
    cb, ca = _cost(m, n, qb), _cost(m, n, qa)
    sigma = _series(data, "singular_values", p)
    if (sigma[1:] > sigma[:-1]).any():
        raise ValueError("singular_values must be in descending order")
    gains = _series(data, "adapter_gains", p)
    # Do not assume diminishing adaptation gains when selecting the best prefix.
    cumulative = np.r_[0., np.cumsum(gains)]
    useful_ranks = np.r_[0, np.maximum.accumulate(np.where(gains > 0, np.arange(1, p + 1), 0))]
    tails = np.r_[np.cumsum(sigma[::-1] ** 2)[::-1], 0.]
    rounding = np.zeros(p + 1)
    if qb < 32:
        s = _series(data, "base_column_steps", p)
        t = _series(data, "base_row_steps", p)
        rounding = np.r_[0., np.cumsum((m*s*s + n*(sigma*t)**2)/12 + m*n*s*s*t*t/144)]
    options = []
    for k in range(min(p, budget // cb) + 1):
        r = int(useful_ranks[min(p, (budget - cb*k) // ca)])
        error = tails[k] + rounding[k]
        options.append((error - cumulative[r], cb*k + ca*r, k, r))
    score, used, k, r = min(options)
    allotment = budget - ca*r
    quant_rank = min(p, allotment // cb)
    fp32_rank = min(p, allotment // _cost(m, n, 32))
    predicted = tails[quant_rank] + rounding[quant_rank]
    reference = tails[fp32_rank]
    pre = post = None
    if qb < 32:
        def certificate(e, f):
            h = quant_rank
            bound = np.sqrt(tails[h] + (np.linalg.norm(e[:h]) + np.linalg.norm(sigma[:h]*f[:h]))**2)
            bound += np.dot(e[:h], f[:h])
            return {"bound": float(bound), "certified": bool(bound <= np.sqrt(reference))}
        pre = certificate(np.sqrt(m)*s/2, np.sqrt(n)*t/2)
        e = _series(data, "base_column_error_norms", p, optional=True)
        f = _series(data, "base_row_error_norms", p, optional=True)
        if (e is None) != (f is None):
            raise ValueError("provide both factor error arrays to compute the a posteriori certificate")
        if e is not None:
            post = certificate(e, f)
    return {"base_rank": k, "adapter_rank": r, "base_bits": qb, "adapter_bits": qa,
            "bytes_used": used, "unused_bytes": budget-used, "objective": float(score),
            "crossover": {"base_allotment_bytes": allotment, "candidate_rank": quant_rank,
                          "fp32_rank": fp32_rank, "predicted_squared_error": float(predicted),
                          "fp32_squared_error": float(reference), "predicted_better": bool(predicted < reference),
                          "pre_rounding": pre, "a_posteriori": post}}
