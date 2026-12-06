"""Generate all figures from result files (no number is typed by hand).

Outputs vector PDFs in results/figures/. Missing result files are skipped with a message.
Usage: python scripts/generate_figures.py
"""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Fixed method -> (color, marker, linestyle, label). Categorical order validated for CVD separation.
STYLE = {
    "braca_greedy": ("#84b9f3", "o", ":", "BRaCA (op-norm floor)"),
    "braca": ("#257de0", "o", "-", "BRaCA (merged spectrum)"),
    "braca_sure": ("#257de0", "o", "-", "BRaCA (risk-aware)"),
    "braca_wrel": ("#257de0", "o", "-", "BRaCA (activation-aware)"),
    "braca_quant": ("#0b2f6b", "D", "-", "BRaCA, quantized base"),
    "quant_then_lora_r4": ("#6a4ce2", "P", "-.", "Quantized base + LoRA (r=4)"),
    "trainable_rankK": ("#ec4647", "X", "--", "Trainable rank-K (same storage)"),
    "validation_ratio": ("#f47230", "s", "--", "Validation selected ratio"),
    "validation": ("#f47230", "s", "--", "Validation selected split"),
    "svd_then_lora_r4": ("#00b894", "^", "-.", "SVD then LoRA (r=4)"),
    "magnitude_then_lora_r4": ("#f2a600", "v", ":", "Magnitude then LoRA (r=4)"),
    "uniform_half": ("#ee7fac", "D", "--", "Uniform rank, 1:1"),
    "zero_shot_compressed": ("#008a17", "x", ":", "Compressed, no adaptation"),
    # slot 5 is shared with uniform_half; the two never appear in the same figure
    "adalora": ("#ee7fac", "<", (0, (3, 1, 1, 1)), "SVD base + AdaLoRA"),
    # 4-bit versions of two baselines (amendment 1.12): same hue as the fp32 version, hollow markers
    "validation_ratio_q4": ("#f47230", "s", (0, (1, 1)), "Validation split, 4-bit base"),
    "magnitude_q4_lora_r4": ("#f2a600", "v", (0, (1, 1)), "Magnitude + LoRA, 4-bit base"),
}
HOLLOW = ("validation_ratio_q4", "magnitude_q4_lora_r4")
REF = {"full_ft_dense": ("#191919", "-", "Full fine-tuning (dense)"),
       "lora_dense": ("#666666", "--", "LoRA on dense base"),
       "lora_dense_r8": ("#666666", "--", "LoRA r=8 on dense base"),
       "zero_shot_dense": ("#999999", ":", "Dense, no adaptation"),
       "bn_recal_dense": ("#999999", "-.", "Dense, BN recalibrated")}

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "lines.linewidth": 1.4,
                     "lines.markersize": 4, "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif"})
COL = 3.21  # half the SPL text width with 1.04-in side margins (6.42 in), so figures print at true size


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def fig_synthetic_tradeoff():
    f = RES / "synthetic" / "ofat" / "runs.csv"
    if not f.exists():
        print("skip synthetic tradeoff (no results)")
        return
    r = pd.read_csv(f)
    cfgs = [("default", r"$\gamma=0.2$ (default)"), ("task_strength_0.4", r"$\gamma=0.4$")]
    fig, axes = plt.subplots(1, 2, figsize=(COL * 2, 1.9), sharey=False)
    for ax, (cid, title) in zip(axes, cfgs):
        sub = r[r.cfg_id == cid]
        for K, c in zip((8, 16, 24), ("#257de0", "#f47230", "#00b894")):
            g = sub[sub.K == K].groupby("r")
            m, h = g.rel_error.mean(), g.rel_error.apply(ci)
            ax.errorbar(m.index, m.values, yerr=h.values, color=c, marker="o", ms=3, capsize=1.5, lw=1.2,
                        label=f"$K={K}$ estimated")
            a = g.approx_error.mean() / g.abs_error.mean() * g.rel_error.mean()
            ax.plot(a.index, a.values, color=c, ls=":", lw=1.0, label=f"$K={K}$ noiseless $e(k,r)$")
            up = g.upper_split_invariant.mean() / g.abs_error.mean() * g.rel_error.mean()
            ax.plot(up.index, up.values, color=c, ls="--", lw=0.8, alpha=0.7)
        ax.axvline(3, color="#666666", lw=0.6)
        ax.set_xlabel("adapter rank $r$ (base rank $k=K-r$)")
        ax.set_ylabel(r"$\|\hat W_k+\hat D-W^\star\|_F/\|W^\star\|_F$")
        ax.set_title(title, fontsize=8)
        ax.set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, loc="lower center", fontsize=7)
    fig.tight_layout(rect=(0, .23, 1, 1))
    fig.savefig(FIG / "fig_synthetic_tradeoff.pdf")
    plt.close(fig)
    print("wrote fig_synthetic_tradeoff.pdf")


def fig_phase(write_summary=True):
    f = RES / "synthetic" / "phase" / "selections.csv"
    if not f.exists():
        print("skip phase (no results)")
        return
    s = pd.read_csv(f)
    s["g"] = s.cfg_id.str.extract(r"_g([0-9.]+)_").astype(float)
    s["eta"] = s.cfg_id.str.extract(r"_eta([0-9.]+)$").astype(float)
    gs, es = sorted(s.g.unique()), sorted(s.eta.unique())
    piv_r = s[s.method == "oracle_best"].groupby(["g", "eta"]).r.mean().unstack()
    base = s[s.method == "base_only"].set_index(["g", "eta", "seed"]).rel_error
    best = s[s.method == "oracle_best"].set_index(["g", "eta", "seed"]).rel_error
    gain = (1 - best / base).groupby(["g", "eta"]).mean().unstack()
    reg = s[s.method == "braca"].groupby(["g", "eta"]).regret.mean().unstack()
    regv = s[s.method == "validation"].groupby(["g", "eta"]).regret.mean().unstack()
    fig, axes = plt.subplots(1, 3, figsize=(COL * 2, 1.8))
    for ax, M, title, cmap, fmt in ((axes[0], piv_r, "oracle-best adapter rank $r$", "Blues", "{:.1f}"),
                                    (axes[1], gain * 100, "error reduction vs. $r=0$ (%)", "Blues", "{:.0f}"),
                                    (axes[2], reg * 100, "BRaCA regret (%)", "Oranges", "{:.0f}")):
        im = ax.imshow(M.values, origin="lower", cmap=cmap, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6,
                        color="white" if v > np.nanmax(M.values) * 0.6 else "#191919")
        ax.set_xticks(range(len(es)), [f"{e:g}" for e in es])
        ax.set_yticks(range(len(gs)), [f"{g:g}" for g in gs])
        ax.set_xlabel(r"noise level $\eta$")
        ax.set_title(title, fontsize=7.5)
        ax.grid(False)
    axes[0].set_ylabel(r"task strength $\gamma$")
    fig.tight_layout()
    fig.savefig(FIG / "fig_phase_diagram.pdf")
    plt.close(fig)
    if write_summary:
        pd.DataFrame({"validation_regret_mean_pct": (regv * 100).stack(),
                      "braca_regret_mean_pct": (reg * 100).stack()}).to_csv(RES / "tables" / "phase_regret.csv")
    print("wrote fig_phase_diagram.pdf")


def pareto(ax, df, metric, methods, refs, ylabel):
    for mth in methods:
        sub = df[df.method == mth]
        if sub.empty:
            continue
        g = sub.groupby("budget_frac")
        x = g.bytes.mean() / 1024
        m, h = g[metric].mean(), g[metric].apply(ci)
        c, mk, ls, lab = STYLE[mth]
        ax.errorbar(x.values, m.values, yerr=h.values, color=c, marker=mk, ls=ls, capsize=1.5, label=lab)
    for ref in refs:
        sub = df[df.method == ref]
        if sub.empty:
            continue
        c, ls, lab = REF[ref]
        ax.axhline(sub[metric].mean(), color=c, ls=ls, lw=0.9, label=lab)
    ax.set_xlabel("stored model size (KiB)")
    ax.set_ylabel(ylabel)


def fig_tabular():
    f = RES / "tabular" / "main" / "runs.csv"
    if not f.exists():
        print("skip tabular (no results)")
        return
    r = pd.read_csv(f)
    meths = ["braca_sure", "validation_ratio", "svd_then_lora_r4", "magnitude_then_lora_r4", "quant_then_lora_r4", "trainable_rankK", "zero_shot_compressed"]
    conds = [("pima", 25, 0.0), ("pima", r[r.dataset == "pima"].n_loc.max(), 0.0), ("wdbc", 50, 0.0), ("wdbc", 50, 0.25)]
    fig, axes = plt.subplots(1, 4, figsize=(COL * 2, 1.9))
    for ax, (ds, n, z) in zip(axes, conds):
        sub = r[(r.dataset == ds) & (r.n_loc == n) & (r.noise == z)]
        pareto(ax, sub, "test_auc", meths, ["full_ft_dense", "zero_shot_dense"], "test AUC")
        ax.set_title(f"{ds.upper()}, $n$={n}" + (f", noise {z:g}" if z else ""), fontsize=7.5)
    axes[0].legend(frameon=False, fontsize=5.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_tabular_pareto.pdf")
    plt.close(fig)
    print("wrote fig_tabular_pareto.pdf")


def fig_cifar_budget():
    fig_budget("cifar")
    fig_budget("speech")
    fig_storage_compact()
    fig_vit()


def fig_storage_compact():
    """Single-column Letter figure, two panels. (a) CIFAR-10-C mean accuracy against actual stored bytes for the
    leading methods at every budget up to 20%, with the range where a quantized base fits only below 4 bits shaded;
    (b) per-cell paired BRaCA gains at the 10% budget over the strongest compressed baselines."""
    files = [f for d in ("main", "v13", "adalora", "b05", "b08", "b125", "qbraca", "qbase")
             for f in sorted((RES / "cifar" / d).glob("runs_sev*_n*.csv"))]
    if not files:
        return
    r = pd.concat([pd.read_csv(f) for f in files])
    r["test_acc"] = 100 * r.test_acc
    mib = 2 ** 20
    qbits = int(r[r.method == "braca_quant"].bits.iloc[0]) if (r.method == "braca_quant").any() else None
    # byte caps of each budget (recorded by the AdaLoRA rows, which store the cap of their budget)
    caps = r[r.method == "adalora"].groupby("budget_frac").budget_bytes.first() / mib
    meta = sorted((RES / "cifar" / "b05").glob("meta_sev*_n*.json"))
    need = {int(k): v / mib for k, v in json.loads(meta[0].read_text())["quant_lora_r4_bytes_by_bits"].items()} if meta else {}
    XLO, XHI = 1.6, 10.0  # the 35% budget (~15 MiB), where the leading methods tie, is left to Table II
    meths = {"braca_wrel": "BRaCA", **({"braca_quant": f"BRaCA, {qbits}-bit base"} if qbits else {}), "quant_then_lora_r4": "Quantized + LoRA", "validation_ratio": "Validation selected split",
             "magnitude_then_lora_r4": "Magnitude + LoRA", "adalora": "SVD + AdaLoRA"}
    for m, lab in (("validation_ratio_q4", "Validation split, 4-bit"), ("magnitude_q4_lora_r4", "Magnitude + LoRA, 4-bit")):
        if (r.method == m).any():
            meths[m] = lab
    full = r[r.method == "full_ft_dense"].test_acc.mean()
    pts = {m: r[r.method == m].groupby("budget_frac").agg(x=("bytes", "mean"), y=("test_acc", "mean"), e=("test_acc", ci))
           for m in meths}
    pts = {m: p.assign(x=p.x / mib) for m, p in pts.items()}
    shown = {m: p[p.x <= XHI] for m, p in pts.items()}
    keep = pd.concat([shown[m] for m in ("braca_wrel", "quant_then_lora_r4", "validation_ratio", "magnitude_then_lora_r4") + (("braca_quant",) if qbits else ())
                      + tuple(m for m in HOLLOW if m in shown)])
    YLO = 5 * np.floor(((keep.y - keep.e.fillna(0)).min() - 1.0) / 5)
    YHI = max(86.0, np.ceil(full + 1.5))
    fig = plt.figure(figsize=(COL, 1.66))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.25, 1], wspace=0.42, left=0.105, right=0.985, bottom=0.231, top=0.732)
    ax = fig.add_subplot(gs[0])
    ax.grid(axis="x", visible=False)
    if all(b in need for b in (2, 3, 4)):  # caps in [2-bit, 4-bit) admit a quantized base + LoRA only below 4 bits
        for lo, hi, col, txt in ((need[2], need[3], "#e3ddfa", "2-bit"), (need[3], need[4], "#f1eefc", "3-bit")):
            ax.axvspan(lo, hi, color=col, lw=0, zorder=0)
            ax.text((lo + hi) / 2, YLO + 12, txt, fontsize=4.6, color="#4a3a9a", ha="center", va="center")
    capv = [(f, cx) for f, cx in caps.items() if cx <= XHI]
    for _, cx in capv:
        ax.axvline(cx, color="#9a9a9a", ls=(0, (2, 2)), lw=0.5, zorder=0)
    top = ax.secondary_xaxis("top")  # the budget caps (% of dense convolution bytes) on the top edge
    top.set_xticks([cx for _, cx in capv], [f"{100 * f:g}" for f, _ in capv])
    top.tick_params(length=2, width=0.5, pad=1, labelsize=5.2, colors="#555555")
    top.spines["top"].set_visible(False)
    top.set_xlabel("budget (%)", fontsize=5.5, color="#555555", labelpad=1.5)
    c, ls, lab = REF["full_ft_dense"]
    ax.axhline(full, color=c, ls=ls, lw=0.7, zorder=1, label="Full fine-tuning (dense)")
    off = []
    for m, lab in meths.items():
        p = shown[m]
        c, mk, ls, _ = STYLE[m]
        hol = m in HOLLOW
        ax.errorbar(p.x, p.y, yerr=p.e, color=c, marker=mk, ls=ls, lw=0.9 if hol else 1.0, ms=3.3, mec=c if hol else "white",
                    mfc="white" if hol else c, mew=0.7 if hol else 0.4, elinewidth=0.6, capsize=1.1, capthick=0.6, label=lab,
                    zorder=3.5 if hol else 3)
        off += [(m, x, y) for x, y in zip(p.x, p.y) if y < YLO]
    for m, x, y in off:  # off-scale means: a downward arrow at the floor with the value
        ax.annotate("", xy=(x, YLO + 0.15), xytext=(x, YLO + 3.0), zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=STYLE[m][0], lw=0.8, mutation_scale=4.5))
        ax.text(x - 0.12, YLO + 1.8, f"{y:.0f}", fontsize=4.8, color="#333333", ha="right", va="center")
    ax.set_xlim(XLO, XHI)
    ax.set_ylim(YLO, YHI)
    ax.set_xticks([2, 4, 6, 8, 10])
    ax.set_yticks(np.arange(YLO, YHI + 0.1, 5 if YHI - YLO <= 25 else 10))
    ax.tick_params(labelsize=6)
    ax.set_ylabel("accuracy (%)", fontsize=6.5, labelpad=1)
    ax.set_xlabel("stored model (MiB)", fontsize=6.5, labelpad=1)
    ax.text(-0.02, 1.0, "(a)", transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom", fontweight="bold")
    # (b) per-cell paired gains at 10%
    bx = fig.add_subplot(gs[1])
    bx.grid(axis="x", visible=False)
    unit = ["corruption", "seed"]
    t = r[r.budget_frac == 0.1]
    matched = (t.method == "validation_ratio_q4").any() and qbits
    if matched:  # equal precision: 4-bit BRaCA against the 4-bit baselines and quantization with LoRA
        a = t[t.method == "braca_quant"].set_index(unit).test_acc
        comps = ("validation_ratio_q4", "magnitude_q4_lora_r4", "quant_then_lora_r4")
    else:
        a = t[t.method == "braca_wrel"].set_index(unit).test_acc
        comps = ("validation_ratio", "quant_then_lora_r4", "magnitude_then_lora_r4")
    corr = ["gaussian_noise", "defocus_blur", "fog", "jpeg_compression", "contrast"]
    cn = {"gaussian_noise": "noise", "defocus_blur": "defocus", "fog": "fog", "jpeg_compression": "JPEG", "contrast": "contrast"}
    hi, lo = 0.0, 0.0
    for i, m in enumerate(comps):
        b = t[t.method == m].set_index(unit).test_acc
        d = (a - b).dropna()
        hi, lo = max(hi, d.max()), min(lo, d.min())
        for j, cr in enumerate(corr):
            v = d[d.index.get_level_values(0) == cr].values
            xs = j + (i - 1) * 0.24 + np.linspace(-0.05, 0.05, len(v))
            c, mk, _, _ = STYLE[m]
            hol = m in HOLLOW
            bx.plot(xs, v, ls="none", marker=mk, ms=2.6, color=c, mfc="white" if hol else c, mec=c if hol else "white",
                    mew=0.6 if hol else 0.3, zorder=3)
    bx.axhline(0, color="#555555", lw=0.6, zorder=1)
    bx.set_xlim(-0.6, len(corr) - 0.4)
    step = 4 if hi - lo > 10 else 2
    bx.set_ylim(np.floor(lo - 1), np.ceil(hi + 1))
    bx.set_yticks(np.arange(step * np.floor(lo / step), np.ceil(hi + 1) + 0.1, step))
    bx.set_xticks(range(len(corr)), [cn[c] for c in corr], rotation=90)
    bx.tick_params(axis="x", labelsize=5.2, length=0, pad=1.5)
    bx.tick_params(axis="y", labelsize=6)
    bx.set_ylabel("4-bit BRaCA minus, 10% (pts)" if matched else "BRaCA gain, 10% (pts)", fontsize=5.6 if matched else 6, labelpad=1)
    bx.text(-0.06, 1.06, "(b)", transform=bx.transAxes, fontsize=6.5, ha="right", va="bottom", fontweight="bold")
    h, lab = ax.get_legend_handles_labels()
    if qbits:
        names = {"BRaCA": "BRaCA, fp32 base", f"BRaCA, {qbits}-bit base": f"BRaCA, {qbits}-bit base",
                 "Quantized + LoRA": "Quantized + LoRA", "Validation selected split": "Validation split",
                 "Magnitude + LoRA": "Magnitude + LoRA", "SVD + AdaLoRA": "SVD + AdaLoRA", "Full fine-tuning (dense)": "Full FT"}
        kw = dict(ncol=4, fontsize=5.0, handlelength=1.4, columnspacing=0.55, bbox_to_anchor=(0.5, 1.0))
        if "Validation split, 4-bit" in lab:
            names = {"BRaCA": "BRaCA, fp32", f"BRaCA, {qbits}-bit base": f"BRaCA, {qbits}-bit",
                     "Quantized + LoRA": "Quantized + LoRA", "Full fine-tuning (dense)": "Full FT",
                     "Validation selected split": "Val. split, fp32", "Validation split, 4-bit": "Val. split, 4-bit",
                     "Magnitude + LoRA": "Magnitude, fp32", "Magnitude + LoRA, 4-bit": "Magnitude, 4-bit",
                     "SVD + AdaLoRA": "SVD + AdaLoRA"}
            kw = dict(ncol=5, fontsize=4.7, handlelength=1.3, columnspacing=0.45, bbox_to_anchor=(0.5, 1.0))
    else:
        names = {"BRaCA": "BRaCA", "Quantized + LoRA": "Quantized + LoRA", "Validation selected split": "Validation split",
                 "Magnitude + LoRA": "Magnitude + LoRA", "SVD + AdaLoRA": "SVD + AdaLoRA", "Full fine-tuning (dense)": "Full fine-tuning"}
        kw = dict(ncol=3, fontsize=5.3, handlelength=1.7, columnspacing=0.8, bbox_to_anchor=(0.53, 1.0))
    order = [lab.index(x) for x in names]
    fig.legend([h[i] for i in order], [names[lab[i]] for i in order], loc="upper center", frameon=False,
               handletextpad=0.4, labelspacing=0.15, borderaxespad=0.05, **kw)
    fig.savefig(FIG / "fig_cifar_storage.pdf")
    fig.savefig(FIG / "fig_cifar_storage.png", dpi=250)
    plt.close(fig)
    print("wrote fig_cifar_storage.pdf")


CAP = 10.0  # points; larger paired differences are drawn at the axis edge with their value


def fig_budget(bench):
    """(a) accuracy vs stored size; (b) paired BRaCA-minus-baseline differences per budget."""
    if bench == "cifar":
        files = [f for d in ("main", "v13", "adalora") for f in sorted((RES / "cifar" / d).glob("runs_sev*_n*.csv"))]
    else:
        files = sorted((RES / "speech" / "main").glob("runs_snr*_n*.csv")) + sorted((RES / "speech" / "qbraca").glob("runs_snr*_n*.csv"))
    if not files:
        print(f"skip {bench} budget figure (no results)")
        return
    r = pd.concat([pd.read_csv(f) for f in files])
    if not (r.method == "braca_wrel").any():
        print(f"skip {bench} budget figure (no braca_wrel runs)")
        return
    r["test_acc"] = 100 * r.test_acc
    fig = plt.figure(figsize=(COL * 2, 2.45))
    ax = fig.add_subplot(1, 2, 1)
    meths = ["braca_wrel", "braca_quant", "validation_ratio", "magnitude_then_lora_r4", "quant_then_lora_r4", "adalora",
             "svd_then_lora_r4", "trainable_rankK"]
    for mth in meths:
        if not (r.method == mth).any():
            continue
        g = r[r.method == mth].groupby("budget_frac")
        x = g.bytes.mean() / 2 ** 20
        c, mk, ls, lab = STYLE[mth]
        if mth == "braca_quant":
            lab = f"BRaCA, {int(r[r.method == mth].bits.iloc[0])}-bit base"
        ax.errorbar(x.values, g.test_acc.mean().values, yerr=g.test_acc.apply(ci).values, color=c, marker=mk, ls=ls,
                    capsize=1.5, label=lab)
    for ref in ("full_ft_dense", "bn_recal_dense"):
        c, ls, lab = REF[ref]
        ax.axhline(r[r.method == ref].test_acc.mean(), color=c, ls=ls, lw=0.9, label=lab)
    lo = r[r.method.isin(meths)].groupby(["method", "budget_frac"]).test_acc.mean().min()  # every plotted point visible
    ax.set_ylim(5 * np.floor((lo - 3) / 5), 5 * np.ceil((r[r.method == "full_ft_dense"].test_acc.mean() + 2) / 5))
    ax.set_xlabel("stored model (MiB)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("(a) accuracy vs. storage", fontsize=7.5)
    handles, labels = ax.get_legend_handles_labels()
    ax = fig.add_subplot(1, 2, 2)
    unit = ["corruption", "seed", "budget_frac"]
    a = r[r.method == "braca_wrel"].set_index(unit).test_acc
    comps = [m for m in ("validation_ratio", "magnitude_then_lora_r4", "quant_then_lora_r4", "adalora") if (r.method == m).any()]
    budgets = (0.1, 0.2, 0.35)
    for i, mth in enumerate(comps):
        b = r[r.method == mth].set_index(unit).test_acc
        for j, frac in enumerate(budgets):
            idx = [k for k in a.index.intersection(b.index) if k[2] == frac]
            d = (a.loc[idx] - b.loc[idx]).values
            c, mk, _, lab = STYLE[mth]
            xpos = j + (i - (len(comps) - 1) / 2) * 0.18
            if abs(d.mean()) > CAP:  # off-scale: marker at the edge, labelled with its value
                edge = np.sign(d.mean()) * CAP
                ax.plot(xpos, edge, marker=mk, color=c, ls="none", clip_on=False)
                dy = 3 + 7 * i  # staggered so labels of neighbouring markers do not overlap
                ax.annotate(f"{d.mean():+.1f}", (xpos, edge), xytext=(4, -dy if edge > 0 else dy), textcoords="offset points",
                            fontsize=6, color="#191919", va="top" if edge > 0 else "bottom")
            else:
                ax.errorbar(xpos, d.mean(), yerr=ci(d), color=c, marker=mk, ls="none", capsize=1.5,
                            label=lab if j == 0 else None)
    ax.set_ylim(min(-CAP / 4, ax.get_ylim()[0]), CAP)
    ax.axhline(0, color="#191919", lw=0.8)
    ax.set_xticks(range(len(budgets)), [f"{int(100 * f)}%" for f in budgets])
    ax.set_xlabel("storage budget (share of dense bytes)")
    ax.set_ylabel("BRaCA minus method (points)")
    ax.set_title(f"(b) paired difference, 95% CI (axis capped at {CAP:g})", fontsize=7.5)
    fig.legend(handles, labels, frameon=False, fontsize=6, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(FIG / f"fig_{bench}_budget.pdf")
    fig.savefig(FIG / f"fig_{bench}_budget.png", dpi=200)
    plt.close(fig)
    print(f"wrote fig_{bench}_budget.pdf")


def fig_vit():
    """ViT-Tiny on CIFAR-10-C (amendment 1.13). (a) mean test accuracy against stored bytes; (b) 4-bit BRaCA minus
    each method per budget, mean and 95% interval over the cells."""
    files = [RES / "vit" / g / "runs_sev5_n1000.csv" for g in ("main", "qbase")]
    if not any(f.exists() for f in files):
        print("skip vit figure (no results)")
        return
    if not all(f.is_file() and f.with_name("meta_sev5_n1000.json").is_file() for f in files):
        raise RuntimeError("Both ViT-Tiny run groups must finish before plotting their results")
    r = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if not (r.method == "braca_quant").any():
        return
    r["test_acc"] = 100 * r.test_acc
    meths = {"braca_quant": "BRaCA, 4-bit base", "braca_wrel": "BRaCA, fp32 base", "quant_then_lora_r4": "Quantized + LoRA",
             "validation_ratio": "Validation split, fp32", "validation_ratio_q4": "Validation split, 4-bit",
             "magnitude_then_lora_r4": "Magnitude + LoRA, fp32", "magnitude_q4_lora_r4": "Magnitude + LoRA, 4-bit"}
    meths = {m: l for m, l in meths.items() if (r.method == m).any()}
    fig = plt.figure(figsize=(COL * 2, 2.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.28, left=0.07, right=0.99, bottom=0.30, top=0.93)
    ax = fig.add_subplot(gs[0])
    for m, lab in meths.items():
        g = r[r.method == m].groupby("budget_frac").agg(x=("bytes", "mean"), y=("test_acc", "mean"), e=("test_acc", ci))
        c, mk, ls, _ = STYLE[m]
        hol = m in HOLLOW
        ax.errorbar(g.x / 2 ** 20, g.y, yerr=g.e, color=c, marker=mk, ls=ls, lw=1.0, ms=3.6, mfc="white" if hol else c,
                    mec=c if hol else "white", mew=0.7 if hol else 0.4, elinewidth=0.6, capsize=1.2, label=lab, zorder=3)
    for ref, lab in (("full_ft_dense", "Full fine-tuning (dense)"), ("zero_shot_dense", "Dense, no adaptation")):
        if (r.method == ref).any():
            c, ls, _ = REF[ref]
            ax.axhline(r[r.method == ref].test_acc.mean(), color=c, ls=ls, lw=0.8, label=lab)
    ax.set_xlabel("stored model (MiB)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("(a) accuracy vs. storage", fontsize=7.5)
    bx = fig.add_subplot(gs[1])
    unit = ["corruption", "seed"]
    budgets = sorted(r[r.method == "braca_quant"].budget_frac.unique())
    comps = [m for m in meths if m != "braca_quant"]
    for i, m in enumerate(comps):
        c, mk, _, _ = STYLE[m]
        hol = m in HOLLOW
        for j, f in enumerate(budgets):
            a = r[(r.method == "braca_quant") & (r.budget_frac == f)].set_index(unit).test_acc
            b = r[(r.method == m) & (r.budget_frac == f)].set_index(unit).test_acc
            jj = a.index.intersection(b.index)
            if len(jj) < 2:
                continue
            d = (a.loc[jj] - b.loc[jj]).values
            xpos = j + (i - (len(comps) - 1) / 2) * 0.12
            if abs(d.mean()) > CAP:
                edge = np.sign(d.mean()) * CAP
                bx.plot(xpos, edge, marker=mk, color=c, ls="none", mfc="white" if hol else c, clip_on=False)
                bx.annotate(f"{d.mean():+.0f}", (xpos, edge), xytext=(0, 4 if edge > 0 else -4), textcoords="offset points",
                            fontsize=5, ha="center", va="bottom" if edge > 0 else "top", color="#191919")
            else:
                bx.errorbar(xpos, d.mean(), yerr=ci(d), color=c, marker=mk, ls="none", capsize=1.2, ms=3.4,
                            mfc="white" if hol else c, mec=c, elinewidth=0.6)
    bx.axhline(0, color="#191919", lw=0.8)
    bx.set_ylim(min(-2.0, bx.get_ylim()[0]), CAP)
    bx.set_xticks(range(len(budgets)), [f"{100 * f:g}%" for f in budgets])
    bx.set_xlabel("storage budget (share of dense bytes)")
    bx.set_ylabel("4-bit BRaCA minus method (points)")
    bx.set_title(f"(b) paired difference, 95% CI (capped at {CAP:g})", fontsize=7.5)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6, loc="lower center", ncol=5, handlelength=2.0)
    fig.savefig(FIG / "fig_vit_storage.pdf")
    fig.savefig(FIG / "fig_vit_storage.png", dpi=200)
    plt.close(fig)
    print("wrote fig_vit_storage.pdf")


def fig_cifar():
    files = sorted((RES / "cifar" / "main").glob("runs_sev*_n*.csv"))
    if not files:
        print("skip cifar (no results)")
        return
    r = pd.concat([pd.read_csv(f) for f in files])
    meths = ["braca_sure", "validation_ratio", "svd_then_lora_r4", "magnitude_then_lora_r4", "quant_then_lora_r4", "trainable_rankK", "zero_shot_compressed"]
    keys = sorted(r.groupby(["severity", "n_loc"]).groups)
    fig, axes = plt.subplots(1, len(keys), figsize=(COL * (1 if len(keys) == 1 else 2), 2.0), squeeze=False)
    for ax, (sev, n) in zip(axes[0], keys):
        sub = r[(r.severity == sev) & (r.n_loc == n)].copy()
        sub["test_acc"] *= 100
        pareto(ax, sub, "test_acc", meths, ["full_ft_dense", "lora_dense_r8", "bn_recal_dense"], "test accuracy (%)")
        ax.set_title(f"CIFAR-10-C severity {sev}, $n$={n} (mean of corruptions)", fontsize=7.5)
    axes[0][0].legend(frameon=False, fontsize=5.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_cifar_pareto.pdf")
    plt.close(fig)
    print("wrote fig_cifar_pareto.pdf")


def fig_denoise():
    """Risk across splits, two denoising heatmaps, and the precision crossover."""
    f = RES / "denoising" / "splits.csv"
    if not f.exists():
        print("skip denoising (no results)")
        return
    sp = pd.read_csv(f)
    se = pd.read_csv(RES / "denoising" / "selections.csv")
    K, spec, g0 = 16, "exp", 0.2
    precision = pd.read_csv(RES / "theory_checks" / "precision_bound.csv")
    fig = plt.figure(figsize=(COL * 2, 1.5))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.55, 1.05], left=0.087, right=0.987,
                           bottom=0.26, top=0.84, wspace=0.42)
    ax = fig.add_subplot(grid[0])
    for eta, c, mk in ((0.1, "#257de0", "o"), (1.0, "#f47230", "s"), (3.0, "#00b894", "^")):
        sub = sp[(sp.spectrum == spec) & (sp.K == K) & (sp.gamma == g0) & (sp.eta == eta)]
        g = sub.groupby("r")
        norm_ = g.err2.mean().min()
        ax.plot(g.err2.mean().index, g.err2.mean() / norm_, color=c, marker=mk, ms=2.5, lw=1.2, label=fr"$\eta={eta:g}$")
        ax.plot(g.sure_est.mean().index, g.sure_est.mean() / norm_, color=c, ls=":", lw=1.2)
        best = g.err2.mean().idxmin()
        ax.scatter([best], [1], s=14, c=c, marker=mk, edgecolors="#202020",
                   linewidths=.35, zorder=4)
    ax.set_xlabel("adapter rank $r$ ($k=16-r$)")
    ax.set_ylabel("risk / min risk")
    ax.plot([], [], color="#191919", lw=1.0, label="true")
    ax.plot([], [], color="#191919", lw=1.0, ls=":", label="SURE")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.45 * (hi - lo))
    ax.legend(frameon=False, fontsize=5.5, ncol=2, loc="upper left", columnspacing=0.8, handlelength=1.6)
    ax.set_title("(a) risk across splits", fontsize=7.5)
    x = se[(se.spectrum == spec) & (se.K == K)]
    piv = x[x.method == "oracle_best"].pivot_table(index="gamma", columns="eta", values="r") / K
    reg = x[x.method == "sure_est_sigma"].pivot_table(index="gamma", columns="eta", values="regret",
                                                        aggfunc=lambda values: values.quantile(.95)) * 100
    maps = grid[1].subgridspec(1, 2, wspace=0.07)
    bx = fig.add_subplot(maps[0])
    cx = fig.add_subplot(maps[1], sharex=bx, sharey=bx)
    max_regret = max(1, np.ceil(reg.to_numpy().max()))
    panels = ((bx, piv, "(b) adapter share", "Blues", 1, [0, .5, 1]),
              (cx, reg, "(c) SURE regret (%)", "Oranges", max_regret, [0, max_regret / 2, max_regret]))
    for ax, matrix, title, cmap, vmax, ticks in panels:
        image = ax.imshow(matrix.values, origin="lower", cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
        noise_labels = [f"{value:g}".lstrip("0") for value in matrix.columns]
        noise_labels[1] = "\n" + noise_labels[1]
        ax.set_xticks(range(matrix.shape[1]), noise_labels, fontsize=6)
        ax.tick_params(axis="x", pad=1)
        ax.set_yticks(range(matrix.shape[0]), [f"{g:g}" for g in matrix.index], fontsize=6)
        ax.grid(False)
        position = ax.get_position()
        ax.set_position([position.x0, position.y0, position.width, .47])
        ax.text(.5, 1.40, title, transform=ax.transAxes, ha="center", va="center", fontsize=7)
        bar_ax = fig.add_axes([position.x0 + .02 * position.width, .852, .94 * position.width, .017])
        bar = fig.colorbar(image, cax=bar_ax, orientation="horizontal", ticks=ticks, format="%g")
        bar.ax.tick_params(labelsize=7, length=1, pad=.3)
        bar.outline.set_linewidth(.3)
    cx.tick_params(axis="y", left=False, labelleft=False)
    bx.set_ylabel(r"task strength $\gamma$")
    fig.text((bx.get_position().x0 + cx.get_position().x1) / 2, 0.027,
             r"noise level $\eta$ ($\propto n^{-1/2}$)", ha="center", fontsize=8)
    plot_precision_crossover(fig.add_subplot(grid[2]), precision)
    fig.savefig(FIG / "fig_denoise.pdf")
    plt.close(fig)
    print("wrote fig_denoise.pdf")


def plot_precision_crossover(ax, precision):
    """Plot the signed reduction in relative Frobenius error for each budget case."""
    predicted = 100 * (precision.rel_err_fp32 - precision.rel_pred)
    measured = 100 * (precision.rel_err_fp32 - precision.rel_err_q)
    lo = min(predicted.min(), measured.min())
    hi = max(predicted.max(), measured.max())
    pad = 0.12 * (hi - lo)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_yscale("symlog", linthresh=10)
    ax.set(xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad),
           xticks=[-100, -10, 0, 10, 50], yticks=[-100, -10, 0, 10, 50])
    ticks = ["-100", "-10", "0", "10", "50"]
    ax.set_xticklabels(ticks)
    ax.set_yticklabels(ticks)
    ax.tick_params(labelsize=5.5)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], lw=0.7, ls=":", color="#626262", zorder=1)
    ax.axhline(0, color="#939393", lw=0.6, zorder=1)
    ax.axvline(0, color="#939393", lw=0.6, zorder=1)
    for (bits, cases), color in zip(precision.groupby("bits"), ("#6a4ce2", "#f47230", "#257de0", "#008a70"), strict=True):
        ax.scatter(predicted.loc[cases.index], measured.loc[cases.index], s=3, linewidths=0,
                   alpha=0.48, label=f"{bits}", color=color, zorder=2)
    ax.legend(title="bits", title_fontsize=5.5, fontsize=5.5, loc="lower right", ncol=2,
              frameon=True, framealpha=0.94, edgecolor="none", handletextpad=0.1,
              columnspacing=0.3, borderpad=0.2, labelspacing=0.25, markerscale=1.8)
    ax.set_xlabel("predicted gain (points)", fontsize=7)
    ax.set_ylabel("measured gain (points)", fontsize=7)
    ax.set_title("(d) precision vs. rank", fontsize=7.5)


if __name__ == "__main__":
    (RES / "tables").mkdir(parents=True, exist_ok=True)
    fig_denoise()
    fig_synthetic_tradeoff()
    fig_phase()
    fig_tabular()
    fig_cifar()
    fig_cifar_budget()
