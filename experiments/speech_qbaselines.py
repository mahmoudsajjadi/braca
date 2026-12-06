"""Replay the equal precision baselines on the Speech Commands cells of protocol 1.5.

Amendment 1.14 uses the same allocation and packing rules as the 4-bit
CIFAR-10-C baselines. A completed cell is written atomically, so retry the
same command after an interruption.

Usage: python experiments/speech_qbaselines.py
"""
from __future__ import annotations

import json
import pathlib
import time
from collections import Counter

import pandas as pd
import torch

from cifar_adapt import B, BUDGETS, DEV, LR_ADAPT, RATIOS, dense_conv_values, fixed_values, set_domain
from cifar_qbaselines import base_specs, run_budget
from speech_common import NOISES, SNR_DB, SPEECH, SpeechCNN, accuracy, norm, shift, target_sets

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "speech" / "qbase"
PROTOCOL = "1.14"
SEEDS = (0, 1, 2)
N_LOCAL = 1000
EPOCHS = 20
BITS = 4


def main():
    set_domain(norm, shift, accuracy)
    manifest = json.loads((SPEECH / "manifest.json").read_text())
    source = SpeechCNN(len(manifest["words"]))
    checkpoint = SPEECH / "speech_cnn_seed0.pt"
    source.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    source.eval()
    caps = {
        fraction: int(fraction * dense_conv_values(source) * B) + fixed_values(source) * B
        for fraction in BUDGETS
    }
    OUT.mkdir(parents=True, exist_ok=True)
    stem = f"snr{int(SNR_DB)}_n{N_LOCAL}"
    csv = OUT / f"runs_{stem}.csv"
    meta = OUT / f"meta_{stem}.json"
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    expected = Counter(
        (fraction, method)
        for fraction in BUDGETS
        for method in ("validation_ratio_q4", "magnitude_q4_lora_r4")
    )
    completed = {(row["corruption"], int(row["seed"])) for row in rows}
    for noise, seed in completed:
        have = Counter(
            (row["budget_frac"], row["method"]) for row in rows
            if row["corruption"] == noise and row["seed"] == seed
        )
        if noise not in NOISES or seed not in SEEDS or have != expected:
            raise ValueError(f"Invalid saved cell: {noise}, seed {seed}")

    t0 = time.monotonic()
    for seed in SEEDS:
        for noise in NOISES:
            if (noise, seed) in completed:
                continue
            raw = target_sets(noise, DEV)
            generator = torch.Generator().manual_seed(seed)
            pool = torch.randperm(len(raw["xpool"]), generator=generator)[:N_LOCAL].to(DEV)
            data = dict(
                xtr=raw["xpool"][pool], ytr=raw["ypool"][pool],
                xva=raw["xva"], yva=raw["yva"], xte=raw["xte"], yte=raw["yte"],
            )
            del raw
            torch.manual_seed(seed)
            specs = base_specs(source, data)
            for fraction in BUDGETS:
                for result in run_budget(source, data, specs, fraction, BITS, EPOCHS):
                    rows.append(dict(corruption=noise, severity=SNR_DB, n_loc=N_LOCAL, seed=seed, **result))
                    values = {k: v for k, v in result.items() if k not in ("plan", "nnz")}
                    print(noise, seed, values, flush=True)
            temp = csv.with_suffix(".csv.tmp")
            pd.DataFrame(rows).to_csv(temp, index=False)
            temp.replace(csv)
            print(f"Completed {noise}, seed {seed}; {len(rows)} rows saved", flush=True)
            del data
            torch.cuda.empty_cache()

    if not meta.exists():
        metadata = dict(
            protocol_version=PROTOCOL, wall_seconds_this_invocation=time.monotonic() - t0,
            epochs=EPOCHS, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
            bits=BITS, fracs=BUDGETS, n_loc=N_LOCAL, snr_db=SNR_DB, seeds=SEEDS, noises=NOISES,
            ratios=RATIOS, lr_adapt=LR_ADAPT, budget_bytes_by_frac=caps, checkpoint=checkpoint.name,
        )
        temp = meta.with_suffix(".json.tmp")
        temp.write_text(json.dumps(metadata, indent=1), encoding="utf-8")
        temp.replace(meta)


if __name__ == "__main__":
    main()
