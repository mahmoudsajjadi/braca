"""Independent-checkpoint timed transfer and alternating LoftQ comparison."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from cifar100_transfer import (CACHE, ROOT, SEEDS, SIZES, RATIOS, EPOCHS, LR, BITS,
                               TransferModel, Bottleneck, configure, data_for, eligible, load_cifar)
from cifar_qbraca import q_build, q_storage
from heldout_precision import sha256
import cifar_adapt as adapt
import cifar_adapt_v13 as v13
from braca import allocation, qbraca
from braca.adapters import BudgetedConv2d, quantize_rows

DEADLINE = 120
URL = "https://download.pytorch.org/models/resnet50-0676ba61.pth"
POLICIES = ("uniform", "braca", "loftq4", "loftq1")


def synchronize():
    torch.cuda.synchronize()
    return time.perf_counter()


def dense_plan(shapes):
    policy = {}
    for name, (m, n) in shapes.items():
        local_cap = 4 * m * n * 15 // 100
        base = qbraca.dense_bytes(m, n, BITS)
        assert base <= local_cap
        rank = min(m, n, (local_cap - base) // (4 * (m + n)))
        policy[name] = (0, rank, True)
    return policy


def loftq_build(source, plan, iterations):
    model = deepcopy(source).requires_grad_(False)
    for name, (_, rank, _) in plan.items():
        layer = adapt.get(model, name)
        module = BudgetedConv2d(layer, "quant", r=rank, bits=BITS)
        weight = layer.weight.detach().reshape(module.m, module.n).cuda()
        correction = torch.zeros_like(weight)
        with torch.no_grad():
            for _ in range(iterations):
                quantized = quantize_rows(weight - correction, BITS)
                if rank:
                    a, singular, b = torch.linalg.svd((weight - quantized).double(), full_matrices=False)
                    root = singular[:rank].sqrt()
                    left, right = (a[:, :rank] * root).float(), (root[:, None] * b[:rank]).float()
                    correction = left @ right
            module.Wd.copy_(quantized.reshape_as(module.Wd))
            if rank:
                module.B.copy_(left.reshape_as(module.B))
                module.A.copy_(right.reshape_as(module.A))
        adapt.set_(model, name, module)
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.requires_grad_(True)
    model.fc.requires_grad_(True)
    return model.cuda()


def evaluate_policy(policy, source, data, seed, shapes, cap, fixed):
    plans = []
    specs = [allocation.LayerSpec(name, m, n, np.ones(min(m, n)), np.zeros(0), min_base_rank=1)
             for name, (m, n) in shapes.items()]
    start = synchronize()
    if policy == "braca":
        torch.manual_seed(seed)
        measured, _ = v13.wrel_specs(source, data, EPOCHS, seed)
        plans.append((None, qbraca.greedy_allocate_quant(measured, cap - fixed, BITS)[0]))
    elif policy == "uniform":
        plans = [(ratio, qbraca.uniform_allocation_quant(specs, cap - fixed, ratio, BITS)[0])
                 for ratio in RATIOS]
    else:
        plans.append((None, dense_plan(shapes)))
    best, attempts = None, []
    for ratio, plan in plans:
        if synchronize() - start >= DEADLINE:
            break
        torch.manual_seed(seed)
        used = q_storage(source, plan, BITS)
        assert used <= cap
        if policy.startswith("loftq"):
            model, val, _ = adapt.fit_lr(lambda: loftq_build(source, plan, int(policy[-1])), data, [LR], EPOCHS)
        else:
            model, val, _ = adapt.fit_lr(lambda: q_build(source, plan, BITS).cuda(), data, [LR], EPOCHS)
        fit_end = synchronize() - start
        attempts.append({"ratio": ratio, "elapsed": fit_end, "val_acc": val,
                         "bytes": used, "plan": plan})
        if fit_end <= DEADLINE and (best is None or val > best[0]):
            best = (val, model, used, ratio, plan, fit_end)
    spent = synchronize() - start
    record = {"policy": policy, "deadline_s": DEADLINE, "elapsed_s": spent,
              "attempts": json.dumps(attempts), "eligible": best is not None}
    if best is not None:
        val, model, used, ratio, plan, fit_end = best
        test = adapt.DOMAIN["accuracy"](model, data["xte"], data["yte"])
        record.update(val_acc=val, test_acc=test, ratio=ratio, bytes=used, plan=json.dumps(plan), completed_s=fit_end)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-cap", action="store_true", help="Run the uniform and BRaCA policies at 10%.")
    original = parser.parse_args().original_cap
    cap_pct = 10 if original else 15
    policies = POLICIES[:2] if original else POLICIES
    configure()
    torch.set_num_threads(6)
    train, test = load_cifar()
    checkpoint = CACHE / "checkpoints" / "resnet50-0676ba61.pth"
    if not checkpoint.exists():
        torch.hub.download_url_to_file(URL, str(checkpoint), hash_prefix="0676ba61", progress=False)
    digest = sha256(checkpoint)
    assert digest.startswith("0676ba61")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    out = ROOT / "results" / ("cifar100_timed_original_cap" if original else "cifar100_timed_loftq")
    out.mkdir(exist_ok=True)
    raw = out / "runs.csv"
    rows = pd.read_csv(raw).to_dict("records") if raw.exists() else []
    done = {(r["seed"], r["n_loc"], r["policy"]) for r in rows}
    for seed in SEEDS:
        torch.manual_seed(seed)
        source = TransferModel(Bottleneck, [3, 4, 6, 3])
        source.load_state_dict(weights)
        source.fc = nn.Linear(source.fc.in_features, 100)
        source.eval()
        shapes = {name: (adapt.get(source, name).weight.shape[0], adapt.get(source, name).weight[0].numel())
                  for name in eligible(source)}
        fixed = 4 * source.fixed_values()
        cap = cap_pct * 4 * adapt.dense_conv_values(source) // 100 + fixed
        for index, size in enumerate(SIZES):
            data, _, _ = data_for(train, test, seed, size)
            shift = (seed + index) % len(policies) if original else (2 * seed + index) % len(policies)
            for policy in policies[shift:] + policies[:shift]:
                if (seed, 100 * size, policy) in done:
                    continue
                row = evaluate_policy(policy, source, data, seed, shapes, cap, fixed)
                rows.append(row | {"seed": seed, "n_loc": 100 * size, "cap_bytes": cap})
                temporary = raw.with_suffix(".tmp")
                pd.DataFrame(rows).to_csv(temporary, index=False)
                temporary.replace(raw)
                print(seed, size, policy, row["elapsed_s"], row.get("test_acc"), flush=True)
            del data
    meta = {"protocol": "1.23" if original else "1.22", "cap_pct": cap_pct, "checkpoint_sha256": digest, "url": URL, "deadline_seconds": DEADLINE,
            "cap_bytes": cap, "fixed_bytes": fixed, "shapes": shapes, "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(), "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
