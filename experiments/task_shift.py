"""SST-2 encoder to AG News topic prediction, preregistered amendment 2.1."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from cifar_common import CACHE
from braca import qbraca
from braca.adapters import quantize_rows
from braca.allocation import LayerSpec

SEEDS = (7001, 7002, 7003)
SIZES = (256, 1024)
CAPS = (.05, .10, .20)
RATIOS = (0., .125, .25, .5)
OUT = Path(__file__).resolve().parents[1] / "results/upgrade/task_shift"


def atomic_json(path, value):
    next_path = path.with_suffix(".part")
    next_path.write_text(json.dumps(value, indent=2), encoding="utf-8")
    next_path.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def project_inputs():
    news = CACHE / "upgrade/news/data"
    files = {key: sorted(news.glob(f"{key}-*.parquet")) for key in ("train", "test")}
    if any(not selected for selected in files.values()):
        raise FileNotFoundError(f"Missing AG News train or test parquet at {news}")
    frames = {key: pd.concat([pd.read_parquet(f) for f in selected], ignore_index=True)
              for key, selected in files.items()}
    return frames, {f.name: sha(f) for selected in files.values() for f in selected}


def encode(frame, tokenizer):
    ids = tokenizer(frame.text.tolist(), max_length=96, padding="max_length",
                    truncation=True, return_tensors="pt")
    return (ids.input_ids.to("cuda"), ids.attention_mask.to("cuda"),
            torch.tensor(frame.label.to_numpy(), device="cuda"))


def split(frame, seed):
    rng = np.random.default_rng(seed)
    by_label = [rng.permutation(np.flatnonzero(frame.label.to_numpy() == label)) for label in range(4)]
    validation = np.concatenate([v[:128] for v in by_label])
    train = {size: rng.permutation(np.concatenate([v[128:128 + size//4] for v in by_label]))
             for size in SIZES}
    return validation, train


def eligible(model):
    return {f"distilbert.{name}": module for name, module in model.distilbert.named_modules()
            if isinstance(module, nn.Linear)}


class BudgetLinear(nn.Module):
    def __init__(self, original, decomposition, k, r, dense):
        super().__init__()
        u, v = decomposition
        self.register_buffer("bias", original.bias.detach().clone())
        self.register_buffer("dense", quantize_rows(original.weight.detach(), 4) if dense else None)
        self.register_buffer("left", quantize_rows(u[:, :k].T.contiguous(), 4).T.contiguous() if k else None)
        self.register_buffer("right", quantize_rows(v[:k].contiguous(), 4) if k else None)
        self.a = nn.Parameter(torch.empty(r, original.in_features, device=u.device)) if r else None
        self.b = nn.Parameter(torch.zeros(original.out_features, r, device=u.device)) if r else None
        if r:
            nn.init.kaiming_uniform_(self.a, a=5 ** .5)

    def forward(self, x):
        if self.dense is not None:
            y = F.linear(x, self.dense, self.bias)
        elif self.left is not None:
            y = F.linear(F.linear(x, self.right), self.left, self.bias)
        else:
            y = self.bias.expand(*x.shape[:-1], -1)
        if self.a is not None:
            y = y + F.linear(F.linear(x, self.a), self.b)
        return y


def batches(data, order, size):
    for idx in order.split(size):
        yield tuple(t.index_select(0, idx) for t in data)


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    counts = torch.zeros(16, device="cuda")
    order = torch.arange(len(data[2]), device="cuda")
    for x, mask, y in batches(data, order, 64):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(input_ids=x, attention_mask=mask).logits.argmax(1)
        counts += torch.bincount(y*4+pred, minlength=16)
    matrix = counts.view(4, 4)
    tp = matrix.diag()
    return float(tp.sum()/matrix.sum()), float((2*tp/(matrix.sum(1)+matrix.sum(0)).clamp_min(1)).mean())


def fresh(source, seed):
    torch.manual_seed(seed)
    model = copy.deepcopy(source)
    model.requires_grad_(False)
    model.pre_classifier.reset_parameters()
    model.classifier.reset_parameters()
    model.pre_classifier.requires_grad_(True)
    model.classifier.requires_grad_(True)
    return model


def pilot(source, train, spec, seed):
    model = fresh(source, seed)
    model.eval()
    mods = eligible(model)
    for layer in mods.values():
        layer.weight.requires_grad_(True)
    halves = []
    for segment in torch.arange(len(train[2]), device="cuda").chunk(2):
        model.zero_grad(set_to_none=True)
        for x, mask, y in batches(train, segment[:64], 32):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, attention_mask=mask, labels=y).loss
            (loss * (len(y)/64)).backward()
        halves.append({n: mod.weight.grad.detach().clone() for n, mod in mods.items()})
    output = []
    for layer in spec:
        g1, g2 = (half[layer.name] for half in halves)
        mean = (g1 + g2)/2
        spread = (g1 - g2)/2
        _, sing, _ = torch.svd_lowrank(mean, q=16, niter=2)
        noise = spread.square().mean()
        gains = (sing.square() - noise*max(layer.m, layer.n)).clamp_min(0)
        norm = mods[layer.name].weight.detach().square().sum().clamp_min(1e-20)
        output.append(LayerSpec(layer.name, layer.m, layer.n, layer.base_gains,
                                (gains/norm).cpu().numpy(), 1))
    return output


def fit(source, decomp, plan, train, validation, seed, linear=BudgetLinear):
    model = fresh(source, seed)
    for name, layer in eligible(model).items():
        model.set_submodule(name, linear(layer, decomp[name], *plan[name]))
    head = list(model.pre_classifier.parameters()) + list(model.classifier.parameters())
    adapter = [p for n, p in model.named_parameters() if n.endswith((".a", ".b"))]
    opt = torch.optim.AdamW([{"params": head, "lr": .001}, {"params": adapter, "lr": .0003}])
    g = torch.Generator(device="cuda").manual_seed(seed)
    model.train()
    for _ in range(3):
        order = torch.randperm(len(train[2]), generator=g, device="cuda")
        for x, mask, y in batches(train, order, 32):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, attention_mask=mask, labels=y).loss
            loss.backward()
            opt.step()
    accuracy, _ = evaluate(model, validation)
    return accuracy, model


def checkpoint(rows, key, outcome):
    atomic_json(OUT / f"cell_{key}.json", outcome)
    rows.extend(outcome)
    path = OUT / "runs.csv"
    next_path = path.with_suffix(".part")
    pd.DataFrame(rows).sort_values(["seed","size","cap","method"]).to_csv(next_path, index=False)
    next_path.replace(path)


def main():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, __version__
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    local = CACHE / "upgrade/distilbert"
    tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
    source = AutoModelForSequenceClassification.from_pretrained(
        local, local_files_only=True, num_labels=4, ignore_mismatched_sizes=True).to("cuda")
    source.requires_grad_(False)
    frames, hashes = project_inputs()
    test = encode(frames["test"], tokenizer)
    layer_shapes, spec, decomp = {}, [], {}
    for name, module in eligible(source).items():
        weight = module.weight.detach()
        u, s, v = torch.linalg.svd(weight, full_matrices=False)
        decomp[name] = (u * s, v)
        m, n = weight.shape
        layer_shapes[name] = [m, n]
        gains = ((s*s)/(s*s).sum()).cpu().numpy()
        spec.append(LayerSpec(name, m, n, gains, np.empty(0), 1))
    eligible_values = sum(m*n for m,n in layer_shapes.values())
    fixed = 4*(sum(p.numel() for p in source.parameters()) - eligible_values)
    OUT.mkdir(parents=True, exist_ok=True)
    atomic_json(OUT / "design.json", dict(
        amendment="2.1", fixed_bytes=fixed, eligible_values=eligible_values, layers=layer_shapes,
        torch=torch.__version__, transformers=__version__, gpu=torch.cuda.get_device_name(0),
        checkpoint_sha256=sha(local/"model.safetensors"), dataset_sha256=hashes,
        seeds=SEEDS, sizes=SIZES, caps=CAPS, validation_ratios=RATIOS))
    rows = [row for f in OUT.glob("cell_*.json") for row in json.loads(f.read_text(encoding="utf-8"))]
    for seed in SEEDS:
        validation_ix, train_ix = split(frames["train"], seed)
        atomic_json(OUT / f"split_{seed}.json",
                    dict(validation=validation_ix.tolist(), train={n: i.tolist() for n,i in train_ix.items()}))
        validation = encode(frames["train"].iloc[validation_ix], tokenizer)
        for size in SIZES:
            work = [cap for cap in CAPS if not (OUT/f"cell_{seed}_{size}_{int(cap*100)}.json").exists()]
            if not work:
                continue
            train = encode(frames["train"].iloc[train_ix[size]], tokenizer)
            clock = time.perf_counter()
            pilot_specs = pilot(source, train, spec, seed)
            torch.cuda.synchronize()
            pilot_seconds = time.perf_counter()-clock
            for fraction in work:
                cap = int(fraction * 4 * eligible_values)
                key = f"{seed}_{size}_{int(fraction*100)}"
                base = qbraca.greedy_allocate_quant(spec, cap, 4)
                braca = qbraca.greedy_allocate_quant(pilot_specs, cap, 4)
                dense_used = sum(qbraca.dense_bytes(L.m,L.n,4) + 16*(L.m+L.n) for L in spec)
                dense = ({L.name:(0,4,True) for L in spec}, dense_used)
                policies = [("base_only", [(None,base)]), ("braca", [(None,braca)]),
                            ("validation", [(a,qbraca.uniform_allocation_quant(spec,cap,a,4)) for a in RATIOS]),
                            ("dense_lora", [(None,dense)] if dense_used <= cap else [])]
                outcome = []
                for method, candidates in policies:
                    row = dict(seed=seed,size=size,cap=fraction,method=method,cap_bytes=cap+fixed)
                    if not candidates:
                        outcome.append(dict(row,status="infeasible",minimum_bytes=dense_used+fixed))
                        continue
                    start = time.perf_counter()
                    best = None
                    for ratio,(plan,used) in candidates:
                        acc,model = fit(source,decomp,plan,train,validation,seed)
                        if best is None or acc > best[0]:
                            best = (acc,model,ratio,plan,used)
                        del model
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter()-start + (pilot_seconds if method=="braca" else 0)
                    val,model,ratio,plan,used = best
                    acc,f1 = evaluate(model,test)
                    adapter_bytes = sum(4*(m+n)*plan[name][1] for name,(m,n) in layer_shapes.items())
                    outcome.append(dict(row,status="ok",val_acc=val,test_acc=acc,macro_f1=f1,
                                        bytes=used+fixed,adapter_bytes=adapter_bytes,ratio=ratio,
                                        seconds=elapsed,plan=json.dumps(plan,sort_keys=True)))
                    del best,model
                checkpoint(rows,key,outcome)
                print(key, [(r["method"],r.get("test_acc"),r.get("bytes")) for r in outcome], flush=True)


if __name__ == "__main__":
    main()
