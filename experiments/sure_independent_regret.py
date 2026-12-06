"""Fixed-target split selection with independent calibration and evaluation draws.

This experiment estimates the best fixed split on calibration noise. Evaluation
then compares that split, the realized-loss oracle, two SURE rules, and the
frozen-only split on fresh noise for the same target. It trains no network.
"""
from __future__ import annotations

from itertools import product
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from braca import compression, recovery
from synthetic import base_spectrum, orth

SEED = 20261204
ROWS, COLS, RANK, BUDGET = 32, 24, 3, 8
SPECTRA, STRENGTH, NOISE = ("exp", "poly"), (0.1, 0.3), (.03, .1, .3, 1., 3.)
N_CAL, N_EVAL = 128, 128


def summarize(row, evaluation):
    row["realized_oracle_share"] = float(evaluation.r_realized.mean() / BUDGET)
    for method in ("estimated", "known", "fixed", "base"):
        loss = evaluation[f"loss_{method}"]
        gap = 100 * (loss - evaluation.loss_realized) / evaluation.loss_realized
        gain = evaluation.loss_base - loss
        row[f"{method}_mean_loss"] = float(loss.mean())
        row[f"{method}_mean_gain_vs_base"] = float(gain.mean())
        row[f"{method}_regret_p95_pct"] = float(gap.quantile(.95))
        row[f"{method}_wins_vs_base"] = int(gain.gt(1e-12).sum())
    return row


def main():
    rng = np.random.default_rng(SEED)
    results = []
    summaries = []
    normalizations = []
    for spectrum, gamma in product(SPECTRA, STRENGTH):
        u = orth(ROWS, COLS, rng)
        v = orth(COLS, COLS, rng)
        spectrum_values = base_spectrum(spectrum, COLS)
        base = (u * spectrum_values) @ v.T
        update = gamma * spectrum_values[0] * (
            (orth(ROWS, RANK, rng) * np.array([1., .8, .6])) @ orth(COLS, RANK, rng).T
        )
        target = base + update
        target_norm2 = float(np.linalg.norm(target) ** 2)
        frozen = [compression.truncate(base, BUDGET - rank) for rank in range(BUDGET + 1)]
        for eta in NOISE:
            sigma = eta * np.linalg.norm(update) / np.sqrt(ROWS * COLS)
            sequences = np.random.SeedSequence(rng.integers(0, 1 << 31)).spawn(2)
            calibration, evaluation = (np.random.default_rng(seq) for seq in sequences)

            def noisy_matrix(random):
                return target + sigma * random.standard_normal((ROWS, COLS))

            def losses(observation):
                return np.array([
                    np.linalg.norm(w + compression.truncate(observation - w, r) - target) ** 2 / target_norm2
                    for r, w in enumerate(frozen)
                ])

            scores = np.array([losses(noisy_matrix(calibration)) for _ in range(N_CAL)])
            mean = scores.mean(axis=0)
            fixed = int(mean.argmin())
            info = dict(spectrum=spectrum, gamma=gamma, eta=eta)
            for r, risk in enumerate(mean):
                normalizations.append(dict(info, rank=r, estimated_fixed_risk=risk))
            rows = []
            for trial in range(N_EVAL):
                y = noisy_matrix(evaluation)
                loss = losses(y)
                realized = int(loss.argmin())
                estimated_noise = recovery.noise_sigma_median(y - base)
                known = int(recovery.sure_split(y, base, BUDGET, sigma ** 2).argmin())
                estimated = int(recovery.sure_split(y, base, BUDGET, estimated_noise ** 2).argmin())
                rows.append(dict(info, trial=trial, r_realized=realized, r_fixed=fixed,
                                 r_known=known, r_estimated=estimated,
                                 loss_realized=loss[realized], loss_fixed=loss[fixed], loss_base=loss[0],
                                 loss_known=loss[known], loss_estimated=loss[estimated]))
            results.extend(rows)
            summaries.append(summarize(dict(info, r_fixed=fixed), pd.DataFrame(rows)))
    out = ROOT / "results" / "denoising_independent"
    out.mkdir(exist_ok=True)
    pd.DataFrame(normalizations).to_csv(out / "calibration.csv", index=False)
    pd.DataFrame(results).to_csv(out / "evaluation.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    metadata = dict(seed=SEED, rows=ROWS, cols=COLS, true_rank=RANK, rank_budget=BUDGET,
                    calibration_draws=N_CAL, evaluation_draws=N_EVAL, independent_draw_streams=True,
                    settings=len(summaries), protocol="1.17", loss="squared Frobenius error / squared target norm")
    (out / "meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(pd.DataFrame(summaries)[["spectrum", "gamma", "eta", "r_fixed",
                                  "estimated_mean_gain_vs_base", "known_mean_gain_vs_base"]].to_string(index=False))


if __name__ == "__main__":
    main()
