"""Diagnostics for the precision crossover, computed from the stored weight-error cases."""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def diagnose(cases):
    """Scores for the high resolution model and a bit rule fitted outside each architecture."""
    cases = cases.copy()
    parts = []
    for net, held in cases.groupby("net"):
        rule = cases[cases.net.ne(net)].groupby("bits").q_better.mean().ge(0.5)
        parts.append(held.assign(bit_prediction=held.bits.map(rule)))
    cases = pd.concat(parts, ignore_index=True)
    cases["abs_error_points"] = 100 * (cases.rel_pred - cases.rel_err_q).abs()
    rows = []
    domains = [(f"{bits}-bit", rows) for bits, rows in cases.groupby("bits")]
    domains += [("3/4/8-bit", cases[cases.bits.ge(3)]), ("all", cases)]
    for scope, domain in domains:
        actual = domain.q_better
        for method, predicted in (("high_resolution", domain.pred_q_better),
                                  ("held_out_bit", domain.bit_prediction),
                                  ("always_quantized", pd.Series(True, index=domain.index))):
            tp = int((predicted & actual).sum())
            tn = int((~predicted & ~actual).sum())
            fp = int((predicted & ~actual).sum())
            fn = int((~predicted & actual).sum())
            positive, negative = tp + fn, tn + fp
            rows.append(dict(scope=scope, method=method, cases=len(domain), tp=tp, tn=tn, fp=fp, fn=fn,
                             prevalence=float(actual.mean()), accuracy=(tp + tn) / len(domain),
                             balanced_accuracy=(tp / positive + tn / negative) / 2 if positive and negative else np.nan,
                             bound_coverage=float(domain.guaranteed_q_better.mean()),
                             bound_false_positive=int((domain.guaranteed_q_better & ~actual).sum()),
                             mae_points=float(domain.abs_error_points.mean()) if method == "high_resolution" else np.nan))
    return cases, pd.DataFrame(rows)


def plot(cases, summary, out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.42, 2.04), layout="constrained")
    bits = sorted(cases.bits.unique())
    labels = [f"{b}-bit" for b in bits]
    audit = summary[summary.scope.isin(labels)].pivot(index="scope", columns="method", values="accuracy").loc[labels]
    x = np.arange(len(bits))
    ax.bar(x - .17, 100 * audit.high_resolution, .34, color="#306486", label="High resolution")
    ax.bar(x + .17, 100 * audit.held_out_bit, .34, alpha=.82, color="#bb651a", hatch="//",
           edgecolor="#633a19", linewidth=.4, label="Bit rule")
    ax.set(xticks=x, xticklabels=bits, ylim=(0, 109), yticks=[0, 25, 50, 75, 100],
           ylabel="correct crossover signs (%)", xlabel="base precision (bits)", title="(a) Crossover classification")
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=2, frameon=False, fontsize=7)
    ax.grid(axis="y", color="#e3e5e7", linewidth=.55)
    ax.set_axisbelow(True)
    for bit in bits:
        group = cases[cases.bits.eq(bit)].abs_error_points
        low, med, high = group.quantile([.05, .5, .95])
        bx.errorbar(labels[bits.index(bit)], med, yerr=[[med - low], [high - med]], color="#306486",
                    fmt="o", ms=4, capsize=3)
    bx.set_yscale("symlog", linthresh=0.001)
    bx.set(ylabel="absolute error (points)", xlabel="base precision (bits)",
           title="(b) Relative error prediction")
    bx.grid(axis="y", color="#e3e5e7", linewidth=.55)
    bx.set_axisbelow(True)
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"fig_precision_diagnostics.{ext}", dpi=300)
    plt.close(fig)


def compact_summary(stats, out):
    rows = []
    for bits in (2, 3, 4, 8):
        group = stats[stats.scope.eq(f"{bits}-bit")].set_index("method")
        baseline = 100 * group.at["held_out_bit", "accuracy"]
        model = 100 * group.at["high_resolution", "accuracy"]
        gain = f"{model - baseline:+.1f}" if model != baseline else "0.0"
        rows.append(f"{bits} & {int(group.at['high_resolution', 'cases'])} & {baseline:.1f} & {model:.1f} & {gain} \\\\")
    out.write_text(
        "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
        "Bits & Cases & Bit rule (\\%) & Model (\\%) & Gain (pp) \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n",
        encoding="utf-8",
    )


def compact_plot(summary, out):
    scored = summary[summary.scope.isin(["2-bit", "3-bit", "4-bit", "8-bit"])]
    scores = scored.pivot(index="scope", columns="method", values="accuracy")
    gain = 100 * (scores.high_resolution - scores.held_out_bit)
    fig, ax = plt.subplots(figsize=(3.10, 1.25), layout="constrained")
    ax.axvline(0, linewidth=.8, color="#555555")
    ax.hlines(gain.index, 0, gain.values, color="#7e98ad", linewidth=1)
    ax.plot(gain, gain.index, "D", ms=4, color="#2c628b")
    ax.set_xlabel("Model minus bit rule (points)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out)
    plt.close(fig)


def main():
    cases, stats = diagnose(pd.read_csv(RESULTS / "theory_checks" / "precision_bound.csv"))
    (RESULTS / "tables").mkdir(exist_ok=True)
    stats.to_csv(RESULTS / "tables" / "precision_diagnostics.csv", index=False)
    cases.to_csv(RESULTS / "tables" / "precision_crossover_cases.csv", index=False)
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none", "font.family": "serif"})
    plot(cases, stats, RESULTS / "figures")
    compact_summary(stats, ROOT.parents[1] / "paper" / "common" / "tab_precision_sign.tex")
    compact_plot(stats, RESULTS / "figures" / "fig_precision_compact.pdf")


if __name__ == "__main__":
    main()
