"""Stress-check the conditional Gaussian allocation certificate."""
from pathlib import Path
import json
import numpy as np


def test():
    rng = np.random.default_rng(20261205)
    alpha, n, sigma = .05, 8, .5
    trials = 10000
    target = rng.normal(size=12)
    x = target + rng.normal(scale=.4, size=(10, 12))
    x[1] = x[0]  # Include an exactly duplicate candidate.
    delta = x - x[0]
    truth = ((x - target)**2).sum(axis=1)
    diffs = truth - truth[0]
    radius = 2 * sigma * np.linalg.norm(delta, axis=1) * np.sqrt(2 * np.log(2 * (len(x)-1) / alpha) / n)
    noise = rng.normal(scale=sigma / np.sqrt(n), size=(trials, len(target)))
    sampling = ((x[None] - (target + noise)[:, None])**2).sum(axis=-1)
    paired = sampling - sampling[:, :1]
    np.testing.assert_allclose(paired - diffs, -2 * (noise @ delta.T), atol=1e-12)
    covered = (np.abs(paired - diffs) <= radius + 1e-12).all(axis=1)
    chosen = (paired + radius).argmin(axis=1)
    oracle = truth.argmin()
    assert np.all(truth[chosen[covered]] <= truth[0] + 1e-12)
    assert np.all(truth[chosen[covered]] <= truth[oracle] + 2 * radius[oracle] + 1e-12)
    # If the observed noise itself is a candidate at a zero target, the claimed
    # bound can fail. This case intentionally violates independence.
    z = np.ones(64)
    adaptive_radius = 2 * np.linalg.norm(z) * np.sqrt(2 * np.log(2 / alpha))
    assert np.square(z).sum() > adaptive_radius
    # Exact sharp and zero-penalty examples from the aligned-coordinate analysis.
    base = np.diag([3., 2., 0.])
    freeze = np.diag([3., 0., 0.])
    errors = []
    for index in (0, 1):
        updated = base.copy()
        updated[index, index] -= 3
        residual = np.linalg.svd(updated - freeze, compute_uv=False)
        oracle_tail = np.linalg.svd(updated, compute_uv=False)[2:]
        errors.append(float((residual[1:]**2).sum() - (oracle_tail**2).sum()))
    assert errors == [4., 0.]
    return {"seed": 20261205, "trials": trials, "joint_event_count": int(covered.sum()),
            "all_conclusions_on_joint_event": True, "reuse_counterexample": True,
            "sharpness_and_zero_example": errors}


if __name__ == "__main__":
    result = test()
    path = Path(__file__).resolve().parents[1] / "results/tables/allocation_certificate_recheck.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
