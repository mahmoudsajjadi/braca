"""Frozen ImageNet-to-CIFAR-100 transfer study (protocol amendment 1.19)."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR100
from torchvision.datasets.utils import download_and_extract_archive
from torchvision.models.resnet import Bottleneck, ResNet

import cifar_adapt as adapt
import cifar_adapt_v13 as v13
from braca import allocation, qbraca
from cifar_common import CACHE
from cifar_qbraca import q_build, q_storage
from heldout_precision import sha256

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
SIZES = (5, 20)
RATIOS = (0.0, .125, .25, .5)
REDUCED = (0.0, .25)
FRAC = .10
EPOCHS = 5
LR = 1e-3
BITS = 4


def eligible(model):
    return [name for name, layer in model.named_modules()
            if name.startswith("layer4.") and isinstance(layer, nn.Conv2d) and layer.kernel_size == (1, 1)]


class TransferModel(ResNet):
    def fixed_values(self):
        all_values = sum(parameter.numel() for parameter in self.parameters())
        all_values += sum(2 * layer.num_features for layer in self.modules() if isinstance(layer, nn.BatchNorm2d))
        return all_values - sum(adapt.get(self, name).weight.numel() for name in eligible(self))


def load_cifar():
    directory = CACHE / "cifar100"
    try:
        train = CIFAR100(directory, train=True, download=False)
    except RuntimeError:
        download_and_extract_archive(
            "https://zenodo.org/records/10089977/files/cifar-100-python.tar.gz?download=1",
            directory, filename=CIFAR100.filename, md5=CIFAR100.tgz_md5,
        )
        train = CIFAR100(directory, train=True, download=False)
    test = CIFAR100(directory, train=False, download=False)
    return train, test


def data_for(train, test, seed, per_class):
    validation, training = [], []
    val_rng = np.random.default_rng(20261205)
    train_rng = np.random.default_rng(seed)
    labels = np.asarray(train.targets)
    for cls in range(100):
        indices = val_rng.permutation(np.flatnonzero(labels == cls))
        validation.extend(indices[:5])
        training.extend(train_rng.permutation(indices[5:])[:per_class])
    train_rng.shuffle(training)
    assert not set(training) & set(validation)
    def tensors(images, targets):
        return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().cuda(), torch.as_tensor(targets).cuda()
    xtr, ytr = tensors(train.data[training], labels[training])
    xva, yva = tensors(train.data[validation], labels[validation])
    xte, yte = tensors(test.data, test.targets)
    return dict(xtr=xtr, ytr=ytr, xva=xva, yva=yva, xte=xte, yte=yte), training, validation


def configure():
    adapt.conv_names = eligible
    v13.conv_names = eligible
    mean = torch.tensor((.485, .456, .406), device="cuda")[None, :, None, None]
    std = torch.tensor((.229, .224, .225), device="cuda")[None, :, None, None]
    def norm(images):
        images = F.interpolate(images.float() / 255, (64, 64), mode="bilinear", align_corners=False)
        return (images - mean) / std
    @torch.no_grad()
    def accuracy(model, images, labels):
        model.eval()
        correct = 0
        for x, y in zip(images.split(128), labels.split(128), strict=True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                correct += (model(norm(x)).argmax(1) == y).sum().item()
        return correct / len(labels)
    adapt.set_domain(norm, norm, accuracy)


def fit(source, plan, data, seed):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    model, val, _ = adapt.fit_lr(lambda: q_build(source, plan, BITS).cuda(), data, [LR], EPOCHS)
    torch.cuda.synchronize()
    fit_time = time.perf_counter() - start
    accuracy = adapt.DOMAIN["accuracy"](model, data["xte"], data["yte"])
    nbytes = q_storage(source, plan, BITS)
    adapter_bytes = sum(r * 4 * (adapt.get(source, name).weight.shape[0] + adapt.get(source, name).weight[0].numel())
                        for name, (_k, r, _dense) in plan.items())
    return {"bytes": nbytes, "adapter_bytes": adapter_bytes, "plan": json.dumps(plan),
            "val_acc": val, "test_acc": accuracy, "fit_seconds": fit_time}


def run_cell(source, data, seed, per_class):
    dense = adapt.dense_conv_values(source)
    eligible_cap = int(FRAC * 4 * dense)
    fixed = 4 * source.fixed_values()
    cap = eligible_cap + fixed
    shapes = {name: [adapt.get(source, name).weight.shape[0], adapt.get(source, name).weight[0].numel()]
              for name in eligible(source)}
    specs = [allocation.LayerSpec(name, m, n, np.ones(min(m, n)), np.zeros(0), min_base_rank=1)
             for name, (m, n) in shapes.items()]
    rows = []
    for rho in RATIOS:
        start = time.perf_counter()
        plan, used = qbraca.uniform_allocation_quant(specs, eligible_cap, rho, BITS)
        planning = time.perf_counter() - start
        row = fit(source, plan, data, seed)
        assert row["bytes"] == fixed + used <= cap
        rows.append(row | {"policy": "uniform", "target_ratio": rho, "plan_seconds": planning})
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    start = time.perf_counter()
    estimated, _ = v13.wrel_specs(source, data, EPOCHS, seed)
    plan, used = qbraca.greedy_allocate_quant(estimated, eligible_cap, BITS)
    torch.cuda.synchronize()
    planning = time.perf_counter() - start
    row = fit(source, plan, data, seed)
    assert row["bytes"] == fixed + used <= cap
    rows.append(row | {"policy": "braca", "target_ratio": None, "plan_seconds": planning})
    return [row | {"n_loc": 100 * per_class, "seed": seed, "cap_bytes": cap, "fixed_bytes": fixed,
                   "budget_fraction": FRAC, "n_eligible_layers": len(shapes)} for row in rows], shapes


def main():
    configure()
    train, test = load_cifar()
    checkpoint = CACHE / "checkpoints" / "resnet50-11ad3fa6.pth"
    checkpoint_digest = sha256(checkpoint)
    if not checkpoint_digest.startswith("11ad3fa6"):
        raise ValueError("Unexpected ImageNet source checkpoint")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    out = ROOT / "results" / "cifar100_transfer"
    out.mkdir(exist_ok=True)
    raw = out / "runs.csv"
    split = out / "splits.json"
    results = pd.read_csv(raw).to_dict("records") if raw.is_file() else []
    indices = json.loads(split.read_text(encoding="utf-8")) if split.is_file() else {}
    done = {(row["seed"], row["n_loc"]) for row in results}
    for seed in SEEDS:
        torch.manual_seed(seed)
        source = TransferModel(Bottleneck, [3, 4, 6, 3])
        source.load_state_dict(weights)
        source.fc = nn.Linear(source.fc.in_features, 100)
        source.eval()
        for per_class in SIZES:
            data, training, validation = data_for(train, test, seed, per_class)
            indices[f"{seed}/{per_class}"] = {"train": training, "validation": validation}
            if (seed, 100 * per_class) not in done:
                rows, _ = run_cell(source, data, seed, per_class)
                results.extend(rows)
                pd.DataFrame(results).to_csv(raw, index=False)
                print("Completed", seed, per_class, [(r["target_ratio"], r["test_acc"]) for r in rows], flush=True)
            del data
    shapes = {name: list(adapt.get(source, name).weight.shape) for name in eligible(source)}
    split.write_text(json.dumps(indices, default=int), encoding="utf-8")
    summary = {"protocol": "1.19", "epochs": EPOCHS, "lr": LR, "seeds": SEEDS, "per_class": SIZES,
               "ratios": RATIOS, "reduced_ratios": REDUCED, "checkpoint_sha256": checkpoint_digest,
               "dataset_md5": CIFAR100.tgz_md5, "cuda": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "layer_shapes": shapes, "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
