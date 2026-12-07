"""Generate manuscript figures from recorded runs without rewriting results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import generate_figures
import matched_architectures_figure
import upgrade_figures
from export_macros import comparison_runs
from generate_figures import ci
from precision_diagnostics import diagnose, plot

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT.parents[1] / "paper" / "common" / "figures"
METHODS = {
    "braca_quant": ("BRaCA, 4-bit", "#174c75", "D"),
    "validation_ratio_q4": ("Validation split, 4-bit", "#a84d17", "s"),
    "magnitude_q4_lora_r4": ("Magnitude + LoRA, 4-bit", "#087563", "^"),
    "quant_then_lora_r4": ("Dense quantization + LoRA", "#634686", "v"),
    "braca_wrel": ("BRaCA, fp32", "#686868", "o"),
}


def plot_budget(data, filename, figures=PAPER):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.42, 2.55), layout="constrained")
    for method, (label, color, marker) in METHODS.items():
        group = data[data.method.eq(method)].groupby("budget_frac")
        means = group.test_acc.mean()
        ax.errorbar(100 * means.index, 100 * means, yerr=100 * group.test_acc.apply(ci),
                    lw=1, color=color, marker=marker, ms=3, capsize=2, label=label)
    for i, method in enumerate(("validation_ratio_q4", "magnitude_q4_lora_r4")):
        _, color, marker = METHODS[method]
        key = ["budget_frac", "corruption", "seed"]
        ref = data[data.method.eq("braca_quant")].set_index(key).test_acc
        other = data[data.method.eq(method)].set_index(key).test_acc
        pair = (ref - other).dropna().groupby("budget_frac")
        means = pair.mean()
        bx.errorbar(100 * means.index + (i - .5) * .8, 100 * means,
                    yerr=100 * pair.apply(ci), lw=1, color=color, marker=marker,
                    ls="none", ms=3, capsize=2)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
    ticks = sorted(100 * data.budget_frac.dropna().unique())
    for axis in (ax, bx):
        axis.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        axis.set_xlabel("Eligible storage cap (%)")
        axis.grid(axis="y", alpha=.25)
    ax.set(title="(a) Test accuracy", ylabel="Mean top-1 accuracy (%)")
    bx.set(title="(b) Matched 4-bit differences", ylabel="BRaCA minus baseline (points)")
    bx.axhline(0, lw=.7, color="0.35", ls="--")
    fig.savefig(figures / filename)
    plt.close(fig)


def main(figures=PAPER):
    figures.mkdir(parents=True, exist_ok=True)
    generate_figures.FIG = figures
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    generate_figures.fig_denoise()
    generate_figures.fig_synthetic_tradeoff()
    for name, data in comparison_runs().items():
        files = {"Cifar": "fig_cifar_budget.pdf", "Speech": "fig_speech_budget.pdf", "Vit": "fig_vit_storage.pdf"}
        plot_budget(data, files[name], figures)
    cases = pd.read_csv(ROOT / "results/theory_checks/precision_bound.csv")
    plot(*diagnose(cases), figures)
    matched_architectures_figure.main(figures)
    return upgrade_figures.plot(figures)


if __name__ == "__main__":
    main()
