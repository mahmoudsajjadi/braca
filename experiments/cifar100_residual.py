"""Matched dense quantization and one-step residual initialization on CIFAR-100."""
from copy import deepcopy
from datetime import datetime, timezone
import json
import time

import pandas as pd
import torch
from torch import nn

import cifar_adapt as adapt
from braca.adapters import BudgetedConv2d, _svd_factors
from braca.qbraca import dense_bytes
from cifar100_transfer import (
    CACHE, EPOCHS, LR, ROOT, SEEDS, SIZES, Bottleneck, TransferModel, configure, data_for,
    eligible, load_cifar,
)


def plan_for(source):
    result = {}
    for name in eligible(source):
        weight = adapt.get(source, name).weight
        m, n = weight.shape[0], weight[0].numel()
        cap = 4 * m * n // 10
        bits = next(bits for bits in (4, 3, 2) if dense_bytes(m, n, bits) <= cap)
        base = dense_bytes(m, n, bits)
        unit = 4 * (m + n)
        rank = min(m, n, (cap - base) // unit)
        result[name] = {"bits": bits, "rank": rank, "bytes": base + rank * unit}
    return result


def build(source, plan, residual_init):
    model = deepcopy(source)
    model.requires_grad_(False)
    for name, row in plan.items():
        layer = adapt.get(model, name)
        rank = row["rank"]
        new = BudgetedConv2d(layer, "quant", r=rank, bits=row["bits"])
        if residual_init and rank:
            with torch.no_grad():
                residual = (layer.weight - new.Wd).reshape(new.m, new.n)
                left, right = _svd_factors(residual, rank)
                new.B.copy_(left.reshape_as(new.B))
                new.A.copy_(right.reshape_as(new.A))
        adapt.set_(model, name, new)
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.requires_grad_(True)
    model.fc.requires_grad_(True)
    return model.cuda()


def main():
    configure()
    train, test = load_cifar()
    source_file = CACHE / "checkpoints" / "resnet50-11ad3fa6.pth"
    weights = torch.load(source_file, map_location="cpu", weights_only=True)
    directory = ROOT / "results" / "cifar100_transfer"
    transfer_meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    indices = json.loads((directory / "splits.json").read_text(encoding="utf-8"))
    output = directory / "residual_runs.csv"
    rows = pd.read_csv(output).to_dict("records") if output.is_file() else []
    completed = {(row["seed"], row["n_loc"]) for row in rows}
    for seed in SEEDS:
        torch.manual_seed(seed)
        source = TransferModel(Bottleneck, [3, 4, 6, 3])
        source.load_state_dict(weights)
        source.fc = nn.Linear(source.fc.in_features, 100)
        source.eval()
        plan = plan_for(source)
        fixed = source.fixed_values() * 4
        cap = fixed + adapt.dense_conv_values(source) * 4 // 10
        used = fixed + sum(item["bytes"] for item in plan.values())
        assert used <= cap
        for size in SIZES:
            if (seed, 100 * size) in completed:
                continue
            data, training, validation = data_for(train, test, seed, size)
            assert indices[f"{seed}/{size}"] == {"train": training, "validation": validation}
            for name, residual_init in (("zero_update", False), ("residual_svd", True)):
                torch.manual_seed(seed)
                torch.cuda.synchronize()
                start = time.perf_counter()
                model, val, _ = adapt.fit_lr(lambda: build(source, plan, residual_init), data, [LR], EPOCHS)
                torch.cuda.synchronize()
                time_fit = time.perf_counter() - start
                acc = adapt.DOMAIN["accuracy"](model, data["xte"], data["yte"])
                rows.append(dict(method=name, seed=seed, n_loc=100 * size, bytes=used, cap_bytes=cap,
                                 fixed_bytes=fixed, plan=json.dumps(plan), val_acc=val, test_acc=acc,
                                 fit_seconds=time_fit))
                print(seed, 100 * size, name, acc, flush=True)
            pd.DataFrame(rows).to_csv(output, index=False)
    metadata = {"protocol": "1.20", "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "layer_shapes": transfer_meta["layer_shapes"], "seeds": SEEDS, "per_class": SIZES,
                "checkpoint_sha256": transfer_meta["checkpoint_sha256"], "epochs": EPOCHS, "learning_rate": LR}
    (directory / "residual_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
