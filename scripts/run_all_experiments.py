"""Run the experiment suites listed in a config file, then regenerate tables, figures and macros.

Usage:
    python scripts/run_all_experiments.py --config configs/quick.yaml     # minutes, CPU only
    python scripts/run_all_experiments.py --config configs/paper.yaml     # the paper (GPU for CIFAR; many hours)
"""
from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def run(cmd):
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
    print(f"  done in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/quick.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    for step in cfg["steps"]:
        run(step.split())
    for s in ("scripts/generate_tables.py", "scripts/generate_figures.py", "scripts/export_macros.py", "scripts/claims_registry.py"):
        run([s])


if __name__ == "__main__":
    main()
