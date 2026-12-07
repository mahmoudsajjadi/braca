"""Amendments 2.7-2.9: gated promotion of pilot arms, SST-2 replication and tuned AdaLoRA control.

Computes the 2.7 gates from the pilot rows, runs the jobs in priority order, verifies after each job and starts no
new cell after BRACA_STOP_AT (default 2026-12-07 07:00). Every grid resumes from its saved cell files.
Usage: python experiments/stage2_overnight.py [--gates-only]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("BRACA_STOP_AT", "2026-12-07 07:00")

import pandas as pd  # noqa: E402

import pilot_diagnostics as pd_mod  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "results/upgrade/stage2"
PILOTS = ROOT / "results/pilots"
LOG = Path(os.environ.get("BRACA_STAGE2_LOG", STAGE / "stage2.log"))
FIVE, THREE = (7001, 7002, 7003, 7004, 7005), (7001, 7002, 7003)


def log(message):
    line = f"[{datetime.now():%m-%d %H:%M}] {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def gates():
    regimes = pd.read_csv(ROOT / "results/upgrade/task_shift_regimes/distilbert/runs.csv")
    frozen = regimes[(regimes.method == "braca") & (regimes.status == "ok")].set_index(["seed", "size", "cap"]).test_acc
    share = regimes[(regimes.method == "braca_share") & (regimes.status == "ok")].set_index(["seed", "size", "cap"]).test_acc
    p1 = pd.read_csv(PILOTS / "p1_text/runs.csv")
    snr = p1[p1.method == "braca_snr"].set_index(["seed", "size", "cap"]).test_acc
    text_gain = 100 * (snr - frozen.reindex(snr.index)).mean()
    cif = pd.read_csv(PILOTS / "p1_cifar/runs.csv")
    cif = cif[cif.method == "braca_snr"].set_index(["corruption", "seed"]).test_acc
    qb = pd.read_csv(ROOT / "results/cifar/qbraca/runs_sev5_n1000.csv")
    qb = qb[(qb.method == "braca_quant") & (qb.bits == 4) & (qb.budget_frac.round(3) == .1)].set_index(["corruption", "seed"]).test_acc
    cifar_gap = 100 * (cif - qb.reindex(cif.index)).mean()
    p3 = pd.read_csv(PILOTS / "p3/runs.csv")
    mixed = p3[p3.method == "braca_mixed"].set_index(["seed", "size", "cap"]).test_acc
    diff = 100 * (mixed - share.reindex(mixed.index))
    by_cap = diff.groupby(level="cap").mean().to_dict()
    result = dict(snr_text_gain_vs_frozen_pp=float(text_gain), snr_text_cells=int(snr.notna().sum()),
                  snr_cifar_gap_vs_braca4_pp=float(cifar_gap), snr_cifar_cells=int(cif.notna().sum()),
                  gate_A=bool(text_gain >= 2.0 and cifar_gap >= -1.0),
                  mixed_minus_share_pp_by_cap={str(k): float(v) for k, v in by_cap.items()},
                  gate_B=bool(any(v >= .5 for v in by_cap.values())), computed=datetime.now().isoformat())
    STAGE.mkdir(parents=True, exist_ok=True)
    (STAGE / "gates.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def verify(job):
    py = sys.executable
    for script in ("scripts/verify_runs.py", "scripts/verify_upgrade_runs.py"):
        res = subprocess.run([py, "-X", "utf8", script], cwd=ROOT, capture_output=True, text=True)
        tail = (res.stdout + res.stderr).strip().splitlines()[-3:]
        log(f"verify after {job}: {script} exit {res.returncode}: {' | '.join(tail)}")


def job(name, fn):
    if pd_mod.past_deadline():
        log(f"skip {name}: past {os.environ['BRACA_STOP_AT']}")
        return
    log(f"start {name}")
    start = time.time()
    try:
        fn()
        log(f"end {name} ({(time.time() - start) / 60:.1f} min)")
    except Exception as error:  # keep the program going; the failure is logged and reported
        log(f"FAILED {name}: {type(error).__name__}: {error}")
    verify(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates-only", action="store_true")
    a = ap.parse_args()
    STAGE.mkdir(parents=True, exist_ok=True)
    g = gates()
    log(f"gates: {json.dumps(g)}")
    if a.gates_only:
        return
    run_text, run_cifar = pd_mod.run_text, pd_mod.run_cifar
    if g["gate_A"]:
        job("2.7 SNR DistilBERT", lambda: run_text("a27_snr", "agnews", (.05, .08, .10, .125), ["braca_snr"], seeds=FIVE,
                                                   sizes=(200, 500, 2000), out_root=STAGE))
        job("2.7 SNR decoder", lambda: run_text("a27_snr_decoder", "agnews", (.05, .08), ["braca_snr"], model="decoder",
                                                seeds=THREE, sizes=(200, 500), out_root=STAGE))
        job("2.7 SNR speech", lambda: run_cifar("speech", (0, 1, 2), (.1,), ("braca_snr",), STAGE / "a27_snr_speech"))
        job("2.7 SNR CIFAR", lambda: run_cifar("cifar", (0, 1, 2), (.08, .1), ("braca_snr",), STAGE / "a27_snr_cifar"))
    else:
        log("gate A not met: SNR pricing not promoted")
    if g["gate_B"]:
        job("2.7 mixed DistilBERT", lambda: run_text("a27_mixed", "agnews", (.08, .10), ["braca_mixed"], seeds=FIVE,
                                                     sizes=(200, 500, 2000), out_root=STAGE))
    else:
        log("gate B not met: mixed precision not promoted")
    arms = ["base_only", "braca_frozen", "validation", "braca_share", "attention_only"] + (["braca_snr"] if g["gate_A"] else [])
    job("2.8 SST-2", lambda: run_text("a28_sst2", "sst2", (.05, .08), arms, model="distilbert_base", seeds=FIVE,
                                      sizes=(200, 500), out_root=STAGE, epochs=5))
    job("2.8 SST-2 boundary", lambda: run_text("a28_sst2_boundary", "sst2", (.10,), ["braca_share", "validation", "dense_q3_lora"],
                                               model="distilbert_base", seeds=THREE, sizes=(200, 500), out_root=STAGE, epochs=5))
    job("2.9 AdaLoRA tuned", lambda: run_text("a29_adalora", "agnews", (.05, .08), ["adalora"], seeds=THREE, sizes=(200, 500),
                                              out_root=STAGE, adalora_lrs=(1e-4, 5e-4, 1e-3)))
    job("2.9 attention-only seed 7003", lambda: run_text("a29_attention", "agnews", (.05, .08), ["attention_only"],
                                                         seeds=(7003,), sizes=(200, 500), out_root=STAGE))
    if g["gate_B"]:
        job("2.7 mixed decoder", lambda: run_text("a27_mixed_decoder", "agnews", (.08, .10), ["braca_mixed"], model="decoder",
                                                  seeds=THREE, sizes=(200, 500), out_root=STAGE))
    log("stage 2 jobs finished")


if __name__ == "__main__":
    main()
