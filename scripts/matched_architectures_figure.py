"""Three-panel display of verified downstream comparisons at matched base precision."""
from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import t

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
KEY = ["corruption", "seed", "budget_frac"]
METHODS = [
    ("validation_ratio_q4", "Validation split", "#a84d17", "s"),
    ("magnitude_q4_lora_r4", "Magnitude + LoRA", "#087563", "^"),
]


def load(path):
    filename = RESULTS / path
    meta = filename.with_name(filename.name.replace("runs_", "meta_")).with_suffix(".json")
    if not filename.is_file() or not meta.is_file():
        raise RuntimeError(f"Incomplete run group: {path}")
    return pd.read_csv(filename)


def pairs(braca, matched, architecture):
    assert matched.bits.eq(4).all()
    keys = pd.MultiIndex.from_frame(matched[KEY].drop_duplicates())
    ref = braca[braca.method.eq("braca_quant")].set_index(KEY)
    assert ref.index.is_unique
    ref = ref.reindex(keys)
    assert ref.bits.eq(4).all() and ref.test_acc.notna().all()
    parts = []
    for method, _, _color, _marker in METHODS:
        sub = matched[matched.method.eq(method)].set_index(KEY)
        assert sub.index.is_unique and set(sub.index) == set(keys)
        sub = sub.reindex(keys)
        assert sub.budget_bytes.eq(ref.budget_bytes).all()
        delta = 100 * (ref.test_acc - sub.test_acc)
        assert np.isfinite(delta).all()
        parts.append(delta.rename("points").reset_index().assign(method=method, architecture=architecture))
    out = pd.concat(parts, ignore_index=True)
    assert out.groupby(["method", "budget_frac"]).size().eq(15).all()
    return out


def main(figures=None):
    cifar = load("cifar/qbase/runs_sev5_n1000.csv")
    upper = RESULTS / "cifar/qbase_higher/meta_sev5_n1000.json"
    if upper.is_file():
        cifar = pd.concat([cifar, load("cifar/qbase_higher/runs_sev5_n1000.csv")], ignore_index=True)
    panel = [
        ("ResNet-18", load("cifar/qbraca/runs_sev5_n1000.csv"), cifar),
        ("Speech CNN", load("speech/qbraca/runs_snr0_n1000.csv"), load("speech/qbase/runs_snr0_n1000.csv")),
        ("ViT-Tiny", load("vit/main/runs_sev5_n1000.csv"), load("vit/qbase/runs_sev5_n1000.csv")),
    ]
    matplotlib.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(6.42, 1.56))
    fig.subplots_adjust(left=.072, right=.99, bottom=.24, top=.73, wspace=.29)
    all_pairs = []
    for index, (ax, (label, braca, matched)) in enumerate(zip(axes, panel)):
        clean = pairs(braca, matched, label)
        all_pairs.append(clean)
        budgets = sorted(clean.budget_frac.unique())
        for method_index, (method, comparison, color, marker) in enumerate(METHODS):
            grouped = clean[clean.method.eq(method)].groupby("budget_frac").points
            med = grouped.mean().reindex(budgets)
            n = grouped.count().reindex(budgets)
            half = t.ppf(.975, n - 1) * grouped.std().reindex(budgets) / np.sqrt(n)
            x = np.arange(len(budgets)) + (-.12 if method_index == 0 else .12)
            ax.errorbar(x, med, yerr=half, color=color, marker=marker, ls="none", ms=4,
                        capsize=2.1, elinewidth=.85, label=comparison)
        ax.axhline(0, linewidth=.75, linestyle="--", color="#3c3c3c")
        ax.set_xticks(np.arange(len(budgets)), [f"{100 * f:g}" for f in budgets])
        ax.tick_params(labelsize=7.5, pad=2)
        ax.set_title(f"({chr(97 + index)}) {label}", fontsize=8.7, pad=4)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=.5, color="#e1e5e7")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Gain (pp)", labelpad=2)
    fig.supxlabel("Budget (% of dense eligible bytes)", y=.04, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5,1),
               fontsize=8, handletextpad=.45, columnspacing=1.8)
    if figures is None:
        pd.concat(all_pairs, ignore_index=True).to_csv(RESULTS / "tables" / "matched_architectures_pairs.csv", index=False)
        figures = RESULTS / "figures"
    for ext in ("pdf", "svg", "png"):
        fig.savefig(figures / f"fig_matched_architectures.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
