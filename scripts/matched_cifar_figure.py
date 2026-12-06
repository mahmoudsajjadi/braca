"""Plot the completed equal-precision CIFAR-10-C comparisons without off-scale observations."""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1] / "results"
MIB = 2 ** 20
METHODS = {
    "braca_quant": ("BRaCA", "#173e66", "D", "-"),
    "validation_ratio_q4": ("Validation split", "#a84d17", "s", "--"),
    "magnitude_q4_lora_r4": ("Magnitude + LoRA", "#087563", "^", ":"),
}


def main():
    braca = pd.read_csv(ROOT / "cifar" / "qbraca" / "runs_sev5_n1000.csv")
    matched = pd.read_csv(ROOT / "cifar" / "qbase" / "runs_sev5_n1000.csv")
    budgets = sorted(matched.budget_frac.unique())
    runs = pd.concat([braca, matched], ignore_index=True)
    runs = runs[runs.budget_frac.isin(budgets) & runs.method.isin(METHODS)]
    assert runs.bits.eq(4).all()
    assert runs.groupby(["method", "budget_frac"]).size().eq(15).all()
    cols = ["corruption", "seed", "budget_frac", "method", "bytes", "test_acc"]
    runs[cols].to_csv(ROOT / "tables" / "matched_cifar_plot.csv", index=False)

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.42, 2.04))
    fig.subplots_adjust(left=.075, right=.985, bottom=.22, top=.75, wspace=.32)
    for method, (label, color, marker, ls) in METHODS.items():
        aggregate = runs[runs.method.eq(method)].groupby("budget_frac")
        x = aggregate.bytes.mean() / MIB
        y = 100 * aggregate.test_acc.mean()
        ax.plot(x, y, color=color, marker=marker, linestyle=ls, lw=1.2, ms=4, label=label)
    ax.set(xlabel="Mean stored model (MiB)", ylabel="Mean test accuracy (%)", title="(a) Test accuracy")

    cells = runs.pivot(index=["budget_frac", "corruption", "seed"], columns="method", values="test_acc")
    for i, method in enumerate(("validation_ratio_q4", "magnitude_q4_lora_r4")):
        _, color, marker, _ = METHODS[method]
        for j, fraction in enumerate(budgets):
            pairs = cells.loc[fraction]
            delta = 100 * (pairs.braca_quant - pairs[method]).to_numpy()
            position = j + (-.15 if i == 0 else .15)
            jitter = np.linspace(-.065, .065, len(delta))
            bx.scatter(position + jitter, delta, color=color, marker=marker, s=10, alpha=.4, linewidths=0)
            bx.plot(position, delta.mean(), color=color, marker=marker, ms=5, markeredgecolor="#ffffff",
                    markeredgewidth=.55, zorder=4)
    bx.axhline(0, color="#333333", linewidth=.75, linestyle="--")
    bx.set(xticks=np.arange(len(budgets)), xticklabels=[f"{100*x:g}%" for x in budgets],
           xlabel="Budget (% of dense eligible bytes)", ylabel="BRaCA minus comparator (pp)",
           title="(b) Accuracy differences by cell")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", frameon=False, ncol=3,
               bbox_to_anchor=(.5,.98), fontsize=8, handlelength=2.2)
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", linewidth=.5, color="#e0e2e5")
        axis.set_axisbelow(True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(ROOT / "figures" / f"fig_matched_cifar.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
