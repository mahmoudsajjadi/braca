"""Build the claims registry: every result macro used in the manuscripts, its value and its source files.

Reads paper/common/results_macros.tex and the manuscript sources, and writes docs/CLAIMS_REGISTRY.md.
Usage: python scripts/claims_registry.py
"""
from __future__ import annotations

import os
import csv
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAPER = pathlib.Path(os.environ["BRACA_PAPER_DIR"]) if "BRACA_PAPER_DIR" in os.environ else ROOT.parents[1] / "paper"
SOURCES = {
    "srs": ("results/upgrade/source_robustness/runs.csv", "scripts/export_macros.py:regime_results", "Independent sources, paired t intervals (amendment 2.4)"),
    "exa": ("results/upgrade/source_robustness/exact_*.json", "scripts/export_macros.py:regime_results", "Exact allocation search (amendment 2.4)"),
    "rgD": ("results/upgrade/task_shift_regimes/distilbert/runs.csv, summary_pairs.csv, summary_layers.csv", "scripts/export_macros.py:regime_results", "Task shift regime map, DistilBERT (amendment 2.6)"),
    "rgQ": ("results/upgrade/task_shift_regimes/decoder/runs.csv, summary_pairs.csv, summary_layers.csv", "scripts/export_macros.py:regime_results", "Task shift regime map, Qwen2.5-0.5B (amendment 2.6)"),
    "sstB": ("results/upgrade/stage2/a28_sst2_boundary/runs.csv", "scripts/export_macros.py:regime_results", "SST-2 boundary at 10 percent (amendment 2.8)"),
    "sst": ("results/upgrade/stage2/a28_sst2/runs.csv", "scripts/export_macros.py:regime_results", "SST-2 with pretrained DistilBERT (amendment 2.8)"),
    "tad": ("results/upgrade/stage2/a29_adalora/runs.csv, a29_attention/runs.csv, results/pilots/p2/runs.csv", "scripts/export_macros.py:regime_results", "Tuned AdaLoRA and attention-only controls (amendment 2.9)"),
    "pil": ("results/pilots/report.csv, results/pilots/p1_cifar/runs.csv", "scripts/export_macros.py:regime_results", "Exploratory calibration pilots"),
    "gate": ("results/upgrade/stage2/gates.json", "scripts/export_macros.py:regime_results", "Promotion gates (amendment 2.7)"),
    "upFrozen": ("results/upgrade/source_robustness/exact_base_*.json", "scripts/export_macros.py:upgrade_results", "Exact frozen-model allocation gaps"),
    "upSource": ("results/upgrade/source_robustness/runs.csv", "scripts/export_macros.py:upgrade_results", "Independent source replication"),
    "upExact": ("results/upgrade/source_robustness/exact_*.json", "scripts/export_macros.py:upgrade_results", "Exact search versus greedy surrogate gaps"),
    "upFmt": ("results/upgrade/task_shift_formats/runs.csv", "scripts/export_macros.py:upgrade_results", "Matched format controls on topic classification"),
    "upCff": ("results/upgrade/cifar100_formats/runs.csv", "scripts/export_macros.py:upgrade_results", "Matched format controls on CIFAR-100"),
    "upCpu": ("results/upgrade/cpu_packed/measurements.json", "scripts/export_macros.py:upgrade_results", "Native packed CPU benchmark"),
    "upTask": ("results/upgrade/task_shift/runs.csv", "scripts/export_macros.py:upgrade_results", "Sentiment to topic task shift"),
    "upHeld": ("results/upgrade/heldout/runs.csv", "scripts/export_macros.py:upgrade_results", "Held-out crossover and certificates"),
    "rpLegacy": ("../../private/original_reproduction/rerun_log.txt", "scripts/export_macros.py:historical_checks", "Reproduced sparse plus low-rank update"),
    "tabNoMin": ("results/tabular/main_v1_0_no_min_rank/runs.csv", "scripts/export_macros.py:historical_checks", "Omitted minimum base rank"),
    "gtCifar": ("results/cifar/", "scripts/export_macros.py:cifar_table", "Cifar generated table cells"),
    "gtScarce": ("results/cifar/main/, results/cifar/n250_b08/, results/cifar/n250_b10/, results/cifar/qbraca_n250/", "scripts/export_macros.py:cifar_scarce", "Scarce generated table cells"),
    "gtSpeech": ("results/speech/", "scripts/export_macros.py:speech_table", "Speech generated table cells"),
    "gtTabular": ("results/tables/tabular_paired_pooled.csv", "scripts/export_macros.py:latex_tables", "Tabular generated table cells"),
    "gtVit": ("results/vit/main/, results/vit/qbase/", "scripts/export_macros.py:vit_table", "Vit generated table cells"),
    "gtPrecisionSign": ("results/theory_checks/precision_bound.csv", "scripts/export_macros.py:precision", "PrecisionSign generated table cells"),
    "edBenchCifar": ("results/cifar/", "scripts/export_macros.py:comparison_runs", "Letter table, CIFAR-10-C"),
    "edBenchVit": ("results/vit/main/, results/vit/qbase/", "scripts/export_macros.py:comparison_runs", "Letter table, ViT-Tiny"),
    "edBenchSpeech": ("results/speech/", "scripts/export_macros.py:comparison_runs", "Letter table, Speech Commands"),
    "ed": ("results/cifar/qbase*, results/speech/qbase*, results/vit/qbase and paired BRaCA runs", "scripts/export_macros.py", "Maximum paired gap against the matched validation sweep"),
    "ct": ("results/cifar100_timed_loftq/runs.csv, results/cifar100_timed_original_cap/runs.csv",
           "experiments/cifar100_timed_loftq.py", "Independent checkpoint, elapsed time cap and iterative LoftQ"),
    "pi": ("results/theory_checks/packed_inference.json", "experiments/packed_inference.py",
           "End-to-end RTX 4070 packed inference and GPU allocator peaks"),
    "tr": ("results/cifar100_transfer/runs.csv, results/cifar100_transfer/residual_runs.csv, results/cifar100_transfer/summary.json",
           "experiments/cifar100_transfer.py, experiments/cifar100_residual.py, scripts/summarize_transfer.py",
           "ImageNet to CIFAR-100 transfer, allocation curves and tuning time"),
    "pc": ("results/theory_checks/precision_compute.csv, results/theory_checks/precision_compute.json",
           "experiments/precision_compute.py", "Exact reconstruction error timing and 16-bit controls"),
    "ho": ("results/theory_checks/heldout_precision.csv, results/theory_checks/heldout_precision.json",
           "experiments/heldout_precision.py", "External ResNet-50 precision rule and actual packed storage"),
    "au": ("results/tables/review_audit.json, results/tables/sensing_phase_eligibility.csv, results/tables/sensing_ofat_eligibility.csv",
           "scripts/audit_review.py", "Sensing injectivity and split-selection audit"),
    "cfVqSearch": ("results/tables/review_audit.json", "scripts/audit_review.py", "Allocation and tuning cost audit"),
    "dn": ("results/denoising/", "experiments/denoising.py", "Direct-observation (SURE) study"),
    "rob": ("results/denoising_robustness/", "experiments/denoising.py --noise t3,rowcorr", "SURE robustness"),
    "syPh": ("results/synthetic/phase/", "experiments/synthetic.py --suite phase", "Sensing phase study"),
    "syOf": ("results/synthetic/ofat/", "experiments/synthetic.py --suite ofat", "Sensing one-factor study"),
    "tab": ("results/tabular/main/, results/tabular/v13/", "experiments/tabular.py, experiments/tabular_v13.py", "Tabular shift adaptation"),
    "cf": ("results/cifar/main/, results/cifar/v13/, results/cifar/adalora/, results/cifar/b05/, b08/, b125/ (5, 8, 12.5% budgets), n250_b08/, n250_b10/ (250 local images)",
           "experiments/cifar_adapt.py, experiments/cifar_adapt_v13.py, experiments/cifar_adalora.py, experiments/cifar_budget5.py",
           "CIFAR-10-C"),
    "cfQb": ("results/cifar/qbraca/ (protocol 1.9), results/cifar/qbraca_n250/ (1.11), results/cifar/quantized_braca_diag/ (bit-width choice)",
             "experiments/cifar_qbraca.py", "CIFAR-10-C, BRaCA with a quantized base"),
    "cfExt": ("results/cifar/qbase_n250/, results/cifar/qbase_higher/, and matching BRaCA runs",
              "experiments/cifar_matched_extension.py, scripts/export_macros.py", "Additional equal precision CIFAR comparisons"),
    "cfVq": ("results/cifar/qbase/ (protocol 1.12)", "experiments/cifar_qbaselines.py", "CIFAR-10-C, validation split with a 4-bit base"),
    "cfMq": ("results/cifar/qbase/ (protocol 1.12)", "experiments/cifar_qbaselines.py", "CIFAR-10-C, magnitude pruning with a 4-bit base"),
    "cfDVq": ("results/cifar/qbase/ against the fp32 runs of the same cells", "experiments/cifar_qbaselines.py", "CIFAR-10-C, validation split with a 4-bit base (paired)"),
    "cfDMq": ("results/cifar/qbase/ against the fp32 runs of the same cells", "experiments/cifar_qbaselines.py", "CIFAR-10-C, magnitude pruning with a 4-bit base (paired)"),
    "cfDQb": ("results/cifar/qbraca/, results/cifar/qbraca_n250/ against the fp32 runs (and results/cifar/qbase/) of the same cells",
              "experiments/cifar_qbraca.py", "CIFAR-10-C, BRaCA with a quantized base (paired differences)"),
    "spQb": ("results/speech/qbraca/ (protocol 1.10)", "experiments/cifar_qbraca.py --bench speech",
             "Speech Commands, BRaCA with a quantized base"),
    "spDQb": ("results/speech/qbraca/ against results/speech/main/", "experiments/cifar_qbraca.py --bench speech",
              "Speech Commands, BRaCA with a quantized base (paired differences)"),
    "spPm": ("results/speech/qbase/ against results/speech/qbraca/ (protocols 1.14 and 1.10)",
             "experiments/speech_qbaselines.py, scripts/export_macros.py",
             "Speech Commands, equal precision comparisons"),
    "dnInd": ("results/denoising_independent/", "experiments/sure_independent_regret.py",
              "Independent draw split estimation and evaluation"),
    "dnAudit": ("results/tables/allocation_audit.json", "scripts/audit_allocation.py", "Realized split risk and regret"),
    "prCert": ("results/theory_checks/precision_certificate.csv, results/tables/precision_certificate_summary.csv",
               "experiments/precision_certificate.py", "Scale-specific deterministic certificates"),
    "prBitRule": ("results/tables/precision_diagnostics.csv", "scripts/precision_diagnostics.py",
                  "Precision crossover, held out architecture bit rule"),
    "prHighRes": ("results/tables/precision_diagnostics.csv", "scripts/precision_diagnostics.py",
                  "Precision crossover, balanced accuracy"),
    "sp": ("results/speech/main/, results/speech/source_training.json", "experiments/speech_source.py, experiments/speech_adapt.py",
           "Speech Commands"),
    "dl": ("results/cifar/distortion_link.csv, results/speech/distortion_link.csv", "experiments/distortion_link.py",
           "Weight distortion and accuracy"),
    "pr": ("results/theory_checks/precision_bound.csv", "experiments/precision_bound.py", "Rank or precision: bounds and high-resolution prediction"),
    "vt": ("results/vit/main/, results/vit/qbase/, results/vit/source_training.json (protocol 1.13)",
           "experiments/vit_source.py, experiments/vit_adapt.py", "ViT-Tiny on CIFAR-10-C"),
    "mem": ("results/memory/", "experiments/memory_profile.py", "Storage, memory, latency"),
    "inv": ("results/invariance/", "experiments/invariance.py", "Rescaling invariance"),
    "rp": ("results/rpca/main/", "experiments/rpca.py", "RPCA phase study"),
}


LITERALS = [
    ("fp32 low rank led only at 8 and 10%; 2-, 3- and 4-bit quantized bases at 8/10, 12.5 and 20% (discussion wording)",
     "`\\cfWrelBest*`, `\\cfQuantBits*`, `\\cfDQuant*` in the CIFAR section above"),
    ("Bit widths 8 and 4 considered for the quantized-base BRaCA; 4 chosen", "`results/cifar/quantized_braca_diag/choice.json`"),
    ("Hardware: RTX 4070 desktop GPU, Core i7-14700F", "`results/memory/hardware.json`"),
]


def main():
    if not (PAPER / "common" / "results_macros.tex").exists():
        print(f"no manuscript sources at {PAPER}; set BRACA_PAPER_DIR to build the registry")
        return
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (PAPER / "common" / "results_macros.tex").read_text(encoding="utf-8").replace("\\ensuremath{-}", "-")))
    texs = [p for p in PAPER.rglob("*.tex") if p.name != "results_macros.tex" and "release" not in p.parts]
    used: dict[str, set[str]] = {}
    locations: dict[str, set[str]] = {}
    for p in texs:
        relative = p.relative_to(PAPER).as_posix()
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            for name in re.findall(r"\\(\w+)", line):
                if name in macros:
                    used.setdefault(name, set()).add(relative)
                    locations.setdefault(name, set()).add(f"{relative}:{lineno}")
    lines = ["# Claims registry", "",
             "Auto-generated by `scripts/claims_registry.py`. Experimental numbers in the manuscripts are macros computed",
             "by `scripts/export_macros.py` from the result files listed here. The few literal numbers that remain are",
             "listed at the end with their sources.", "",
             f"Macros defined: {len(macros)}; used in the manuscripts: {len(used)}; "
             f"unresolved (`??`): {sum('??' in v for v in macros.values())}.", ""]
    for prefix, (res, script, title) in sorted(SOURCES.items(), key=lambda kv: kv[1][2]):
        names = sorted(n for n in used if n.startswith(prefix) and not any(
            n.startswith(q) and len(q) > len(prefix) for q in SOURCES))
        if not names:
            continue
        lines += [f"## {title}", "", f"Results: `{res}` · produced by `{script}`", "",
                  "| Macro | Value | Used in |", "|---|---|---|"]
        lines += [f"| `\\{n}` | {macros[n].replace('|', '/')} | {', '.join(sorted(used[n]))} |" for n in names]
        lines.append("")
    lines += ["## Literal numbers (not macros)", "", "| Claim | Source |", "|---|---|"]
    lines += [f"| {c} | {s} |" for c, s in LITERALS]
    lines.append("")
    out = ROOT / "docs" / "CLAIMS_REGISTRY.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    ledger = PAPER.parent / "evidence" / "claim_registry.csv"
    if ledger.parent.is_dir():
        with ledger.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("macro", "value", "manuscript_locations", "source_data", "source_script", "group", "status"))
            for name in sorted(locations):
                prefix = max((p for p in SOURCES if name.startswith(p)), key=len, default="")
                result, script, group = SOURCES.get(prefix, ("", "", ""))
                status = "NEEDS_VERIFICATION" if not prefix or "??" in macros[name] else "mapped to generated data"
                writer.writerow((name, macros[name], "; ".join(sorted(locations[name])), result, script, group, status))
    print(f"{len(used)} used macros -> {out}")


if __name__ == "__main__":
    main()
