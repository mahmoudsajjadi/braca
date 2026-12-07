"""Reproduce the active manuscript figures on CPU from the recorded data."""
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

import audit_allocation
import generate_figures
import plot_revision
import summarize_transfer


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced_figures"))
    figures = parser.parse_args().output.resolve()
    if "results" in figures.parts:
        parser.error("choose an output directory outside the recorded results")
    additions = plot_revision.main(figures)
    generate_figures.fig_phase(write_summary=False)
    selections = pd.read_csv(plot_revision.ROOT / "results/denoising/selections.csv")
    audit_allocation.plot_allocation(selections, figures)
    summarize_transfer.main(figures, write_summary=False)
    expected = {
        "fig_cifar_budget", "fig_denoise", "fig_empirical_allocation",
        "fig_matched_architectures", "fig_phase_diagram", "fig_precision_diagnostics",
        "fig_speech_budget", "fig_synthetic_tradeoff", "fig_transfer_split", "fig_vit_storage",
    }
    expected.update(additions)
    missing = [name for name in sorted(expected) if not (figures / (name + ".pdf")).is_file()]
    if missing:
        parser.exit(1, f"Missing figure PDFs: {missing}\n")
    print(f"Reproduced {len(expected)} distinct manuscript figure PDFs in {figures}")


if __name__ == "__main__":
    main()
