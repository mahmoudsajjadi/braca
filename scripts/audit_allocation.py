"""Generate empirical allocation diagnostics and check an exact finite-coordinate example."""
from __future__ import annotations

from itertools import product
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
KEY = ["spectrum", "K", "gamma", "eta", "seed"]


def denoising_audit(runs, selections):
    ordered = runs.sort_values("err2").groupby(KEY, sort=False)
    best = ordered.err2.nth(0).set_axis(runs.loc[ordered.err2.nth(0).index, KEY].apply(tuple, axis=1))
    second = ordered.err2.nth(1).set_axis(runs.loc[ordered.err2.nth(1).index, KEY].apply(tuple, axis=1))
    chosen = selections[selections.method.eq("sure_est_sigma")].copy()
    chosen_key = chosen[KEY].apply(tuple, axis=1)
    e0 = chosen_key.map(best)
    e1 = chosen_key.map(second)
    assert e0.notna().all() and e1.notna().all()
    gap = np.divide(e1 - e0, e0, out=np.full(len(chosen), np.inf), where=e0.to_numpy() > 0)
    gap[(e0.eq(0) & e1.eq(0)).to_numpy()] = 0
    boundary = chosen[gap <= 0.01]
    return {
        "instances": len(chosen), "within_one_percent_instances": len(boundary),
        "within_one_percent_exact_selection": float(boundary.regret.le(1e-12).mean()),
        "median_regret_pct": float(100 * chosen.regret.median()),
        "p95_regret_pct": float(100 * chosen.regret.quantile(.95)),
        "worst_regret_pct": float(100 * chosen.regret.max()),
    }


def plot_allocation(selections, figures=RESULTS / "figures"):
    subset = selections[selections.spectrum.eq("exp") & selections.K.eq(16)].copy()
    subset["share"] = subset.r / subset.K
    oracle = subset[subset.method.eq("oracle_best")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.42, 2), layout="constrained")
    for method, label, color, marker in (
        ("oracle_best", "Best tested", "#225b7c", "o"),
        ("sure_est_sigma", "SURE split", "#c26b26", "s"),
    ):
        r = subset[subset.method.eq(method) & subset.gamma.eq(.2)].groupby("eta").share
        low, med, high = r.quantile(.05), r.median(), r.quantile(.95)
        ax.errorbar(med.index, med, [med-low, high-med], color=color, marker=marker, markersize=4,
                    capsize=2, label=label)
    ax.set(xscale="log", xlabel=r"noise level $\eta$", ylabel="adapter share of rank",
           ylim=(-.04, 1.04), title="(a) Allocation under noise")
    ax.legend(frameon=False, fontsize=7)
    matrix = oracle.groupby(["gamma", "eta"]).share.mean().unstack()
    image = bx.imshow(matrix.values, vmin=0, vmax=1, origin="lower", aspect="auto", cmap="viridis")
    bx.set(xticks=np.arange(len(matrix.columns)), xticklabels=[f"{v:g}" for v in matrix.columns],
           yticks=np.arange(len(matrix.index)), yticklabels=[f"{v:g}" for v in matrix.index],
           xlabel=r"noise level $\eta$", ylabel=r"task strength $\gamma$",
           title="(b) Mean best tested adapter share")
    fig.colorbar(image, ax=bx, ticks=[0, .5, 1], label="share")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(figures / f"fig_empirical_allocation.{ext}", dpi=300)
    plt.close(fig)


def check_coordinate_threshold():
    """Enumerate fixed plans in a toy model with assigned storage costs and noise variances."""
    target = np.array([2.2, 1.4, 0.9, .8, .1, .4])
    source = np.array([2.1, 1.2, 0.4, .3, .2, .4])
    variance = np.array([1., 1., 3., 2., 4., 5.])
    bias = np.column_stack((target ** 2, (target - source) ** 2, np.zeros(len(target))))
    var = np.column_stack((np.zeros((len(target), 2)), variance))
    costs = (0, 1, 4)
    feasible = np.array([d for d in product(range(3), repeat=len(target)) if sum(costs[i] for i in d) <= 8])
    coordinates = np.arange(len(target))
    a = bias[coordinates, feasible].sum(axis=1)
    v = var[coordinates, feasible].sum(axis=1)
    a0 = a[v == 0].min()
    wins_at_large_n = a < a0
    thresholds = v[wins_at_large_n] / (a0 - a[wins_at_large_n])
    threshold = thresholds.min(initial=np.inf)
    counts = np.arange(1, 301)
    risks = a[:, None] + v[:, None] / counts
    optimum = risks.argmin(axis=0)
    assert np.isclose(a0, risks.min(axis=0), atol=1e-11, rtol=0).tolist() == (counts <= threshold + 1e-10).tolist()
    assert (np.diff(v[optimum]) >= -1e-12).all()
    assert (np.diff(a[optimum]) <= 1e-12).all()
    return dict(feasible_plans=len(feasible), sample_sizes=len(counts), threshold=float(threshold), matched=True)


def main():
    runs = pd.read_csv(RESULTS / "denoising" / "splits.csv")
    selections = pd.read_csv(RESULTS / "denoising" / "selections.csv")
    summary = denoising_audit(runs, selections)
    summary["controlled_coordinate_example"] = check_coordinate_threshold()
    summary["sensing"] = {}
    for kind in ("phase", "ofat"):
        cases = pd.read_csv(RESULTS / "synthetic" / kind / "runs.csv")
        summary["sensing"][kind] = dict(solves=len(cases), objective_checks_passed=int(cases.premise_holds.sum()),
                                        uniform_restricted_bound_certified=False)
    (RESULTS / "tables" / "allocation_audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none", "font.family": "serif"})
    plot_allocation(selections)
    print(summary)


if __name__ == "__main__":
    main()
