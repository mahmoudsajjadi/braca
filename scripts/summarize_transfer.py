"""Summarize the preregistered transfer policies using validation-only selection."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"


def select(candidates):
    return candidates.loc[candidates.groupby("seed").val_acc.idxmax()].set_index("seed").sort_index()


def main(figures=ROOT / "figures", write_summary=True):
    directory = ROOT / "cifar100_transfer"
    setup = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    rows = pd.read_csv(directory / "runs.csv")
    follow_up = directory / "residual_metadata.json"
    comparator = pd.read_csv(directory / "residual_runs.csv") if follow_up.is_file() else None
    assert len(rows) == 30
    summaries = {}
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.42, 2.35), layout="constrained")
    for ax, (size, cohort) in zip(axes, rows.groupby("n_loc"), strict=True):
        uniform = cohort[cohort.policy.eq("uniform")]
        reduced = uniform[uniform.target_ratio.isin(setup["reduced_ratios"])]
        braca = cohort[cohort.policy.eq("braca")].set_index("seed").sort_index()
        chosen, chosen_full = select(reduced), select(uniform)
        zero = uniform[uniform.target_ratio.eq(0)].set_index("seed").sort_index()
        braca_seconds = braca.fit_seconds + braca.plan_seconds
        grouped = uniform.assign(adapter_share=lambda r: 100 * r.adapter_bytes / (r.cap_bytes - r.fixed_bytes),
                                 accuracy=lambda r: 100 * r.test_acc)
        for _, seed_rows in grouped.groupby("seed"):
            ax.plot(seed_rows.adapter_share, seed_rows.accuracy, "o-", color="#a84d17", alpha=.34, lw=1, ms=3)
        means = grouped.groupby("target_ratio")[["adapter_share", "accuracy"]].mean()
        ax.plot(means.adapter_share, means.accuracy, "o-", color="#a84d17", lw=1.5, ms=4, label="Uniform split")
        braca_share = 100 * braca.adapter_bytes / (braca.cap_bytes - braca.fixed_bytes)
        ax.scatter(braca_share, 100 * braca.test_acc, color="#225b7c", marker="D", s=20, label="BRaCA")
        ax.set(title=f"{size:,} local images", xlabel="Adapter share of eligible cap (%)")
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        by_policy = {
            "zero": {"accuracy": 100 * zero.test_acc.mean(), "time_median": (zero.fit_seconds + zero.plan_seconds).median()},
            "reduced": {"accuracy": 100 * chosen.test_acc.mean(),
                        "time_median": (reduced.fit_seconds + reduced.plan_seconds).groupby(reduced.seed).sum().median()},
            "full": {"accuracy": 100 * chosen_full.test_acc.mean(),
                     "time_median": (uniform.fit_seconds + uniform.plan_seconds).groupby(uniform.seed).sum().median()},
            "braca": {"accuracy": 100 * braca.test_acc.mean(), "time_median": braca_seconds.median(),
                      "adapter_bytes_max": int(braca.adapter_bytes.max())},
        }
        if comparator is not None:
            for name, data in comparator.loc[comparator.n_loc.eq(size)].groupby("method"):
                by_policy[name] = {"accuracy": 100 * data.test_acc.mean(), "time_median": data.fit_seconds.median()}
        summaries[int(size)] = {
            "policies": by_policy,
            "braca_minus_reduced_pp": 100 * (braca.test_acc - chosen.test_acc).mean(),
            "reduced_zero_count": int(chosen.target_ratio.eq(0).sum()),
            "full_zero_count": int(chosen_full.target_ratio.eq(0).sum()),
            "evaluation_seeds": len(braca),
        }
    axes[0].set_ylabel("Test top-1 accuracy (%)")
    axes[0].legend(loc="best", fontsize=7, frameon=False)
    for ext in ("pdf", "png"):
        fig.savefig(figures / f"fig_transfer_split.{ext}", dpi=250)
    plt.close(fig)
    if not write_summary:
        return
    output = {"cohorts": summaries, "layers": rows.n_eligible_layers.iloc[0].item(),
              "model_cap_mib": rows.cap_bytes.iloc[0] / 2**20,
              "eligible_cap_mib": (rows.cap_bytes.iloc[0] - rows.fixed_bytes.iloc[0]) / 2**20,
              "fixed_mib": rows.fixed_bytes.iloc[0] / 2**20, "cells": len(rows) // 5,
              "residual_baseline_bits": sorted({layer["bits"] for plan in comparator.plan for layer in json.loads(plan).values()})}
    (directory / "summary.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
