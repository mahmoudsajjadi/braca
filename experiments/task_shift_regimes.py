"""Task-shift regime map, preregistered amendment 2.6.

DistilBERT (SST-2) and Qwen2.5-0.5B to AG News topic prediction at caps of 5, 8, 10 and 12.5 percent with 200, 500
and 2000 adaptation examples. Arms: base only, frozen 2.1 BRaCA pricing, uniform validation split, share-matched
layerwise BRaCA, dense 4-bit / 3-bit / NF4 bases with LoRA, and four-step LoftQ at 4 and 3 bits.
Usage: python experiments/task_shift_regimes.py --model distilbert   (or --model decoder)
Results: results/upgrade/task_shift_regimes/<model>/cell_<seed>_<size>_<cap>.json and runs.csv
"""
from __future__ import annotations

import argparse
import gc
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from cifar_common import CACHE
from braca import qbraca
from braca.adapters import quantize_rows
from braca.allocation import LayerSpec
from task_shift import atomic_json, project_inputs, sha
from task_shift_formats import nf4

CAPS = (.05, .08, .10, .125)
SIZES = (200, 500, 2000)
RATIOS = (0., .125, .25, .5)
SEEDS = {"distilbert": (7001, 7002, 7003, 7004, 7005), "decoder": (7001, 7002, 7003)}
HEADS = {"distilbert": ("pre_classifier", "classifier"), "decoder": ("score",)}
TRUNK = {"distilbert": "distilbert", "decoder": "model"}
DENSE_ARMS = ("dense_q4_lora", "dense_q3_lora", "nf4_lora", "loftq4_q4", "loftq4_q3")
ROOT_OUT = Path(os.environ.get("BRACA_REGIME_OUT",
                               Path(__file__).resolve().parents[1] / "results/upgrade/task_shift_regimes"))


def split(frame, seed, sizes=SIZES):
    """2.1 construction: 128 validation examples per class, then nested class-balanced adaptation sets."""
    rng = np.random.default_rng(seed)
    by_label = [rng.permutation(np.flatnonzero(frame.label.to_numpy() == label)) for label in range(4)]
    validation = np.concatenate([v[:128] for v in by_label])
    train = {size: rng.permutation(np.concatenate([v[128:128 + size // 4] for v in by_label])) for size in sizes}
    return validation, train


def encode(frame, tokenizer):
    ids = tokenizer(frame.text.tolist(), max_length=96, padding="max_length", truncation=True, return_tensors="pt")
    return (ids.input_ids.to("cuda"), ids.attention_mask.to("cuda"),
            torch.tensor(frame.label.to_numpy(), device="cuda"))


def batches(data, order, size):
    for idx in order.split(size):
        yield tuple(t.index_select(0, idx) for t in data)


class RegimeLinear(nn.Module):
    """Frozen base (q-bit low-rank factors, a dense q-bit or NF4 matrix, or nothing) plus an fp32 adapter B A."""

    def __init__(self, original, decomposition, k, r, dense, method="lowrank", bits=4):
        super().__init__()
        w = original.weight.detach().to("cuda")
        u, v = (t.to("cuda") for t in decomposition)
        self.register_buffer("bias", None if original.bias is None else original.bias.detach().to("cuda").clone())
        self.out_features = original.out_features
        self.dense = self.left = self.right = None
        a = b = None
        if method == "lowrank":
            if dense:
                self.dense = quantize_rows(w, bits)
            elif k:
                self.left = quantize_rows(u[:, :k].T.contiguous(), bits).T.contiguous()
                self.right = quantize_rows(v[:k].contiguous(), bits)
        elif method == "dense":
            self.dense = quantize_rows(w, bits)
        elif method == "nf4":
            self.dense = nf4(w)
        elif method == "loftq":
            correction = 0
            for _ in range(4):
                self.dense = quantize_rows(w - correction, bits)
                if r:
                    left, s, right = torch.linalg.svd(w - self.dense, full_matrices=False)
                    half = s[:r].sqrt()
                    b, a = left[:, :r] * half, right[:r] * half[:, None]
                    correction = b @ a
        else:
            raise ValueError(method)
        self.a = nn.Parameter(torch.empty(r, original.in_features, device=w.device)) if r else None
        self.b = nn.Parameter(torch.zeros(original.out_features, r, device=w.device)) if r else None
        if r:
            nn.init.kaiming_uniform_(self.a, a=5 ** .5)
            if a is not None:
                with torch.no_grad():
                    self.a.copy_(a)
                    self.b.copy_(b)

    def forward(self, x):
        if self.dense is not None:
            y = F.linear(x, self.dense, self.bias)
        elif self.left is not None:
            y = F.linear(F.linear(x, self.right), self.left, self.bias)
        else:
            y = x.new_zeros(*x.shape[:-1], self.out_features)
            if self.bias is not None:
                y = y + self.bias
        if self.a is not None:
            y = y + F.linear(F.linear(x, self.a), self.b)
        return y


class Task:
    def __init__(self, model_name):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.name = model_name
        local = CACHE / "upgrade" / model_name
        self.tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        # The source stays in CPU memory; only working copies go to the GPU (needed for the 0.5B decoder on 12 GB).
        self.source = AutoModelForSequenceClassification.from_pretrained(
            local, local_files_only=True, num_labels=4, ignore_mismatched_sizes=True,
            torch_dtype=torch.float32)
        self.source.config.pad_token_id = self.tokenizer.pad_token_id
        self.source.requires_grad_(False)
        self.checkpoint_sha = sha(local / "model.safetensors")

    def eligible(self, model):
        trunk = getattr(model, TRUNK[self.name])
        return {f"{TRUNK[self.name]}.{n}": m for n, m in trunk.named_modules() if isinstance(m, nn.Linear)}

    def fresh(self, seed, full_gpu=True):
        """Copy of the source with a newly initialized head on the GPU. With full_gpu=False the trunk stays on the
        CPU until its eligible layers are replaced (fit moves the model afterwards). The head is reset on the GPU
        right after seeding, so initializations match a GPU-resident source."""
        model = copy.deepcopy(self.source)
        model.requires_grad_(False)
        if full_gpu:
            model.to("cuda")
        torch.manual_seed(seed)
        for head in HEADS[self.name]:
            getattr(model, head).to("cuda")
            getattr(model, head).reset_parameters()
            getattr(model, head).requires_grad_(True)
        return model


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    counts = torch.zeros(16, device="cuda")
    for x, mask, y in batches(data, torch.arange(len(data[2]), device="cuda"), 64):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(input_ids=x, attention_mask=mask).logits.argmax(1)
        counts += torch.bincount(y * 4 + pred, minlength=16)
    matrix = counts.view(4, 4)
    tp = matrix.diag()
    return float(tp.sum() / matrix.sum()), float((2 * tp / (matrix.sum(1) + matrix.sum(0)).clamp_min(1)).mean())


def pilot(task, train, spec, seed):
    """Frozen 2.1 pricing: half-pilot gradients, rank-16 spectrum, noise-floor discount, pretrained-energy scale."""
    model = task.fresh(seed)
    model.eval()
    mods = task.eligible(model)
    for layer in mods.values():
        layer.weight.requires_grad_(True)
    halves = []
    for segment in torch.arange(len(train[2]), device="cuda").chunk(2):
        model.zero_grad(set_to_none=True)
        for x, mask, y in batches(train, segment[:64], 32):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, attention_mask=mask, labels=y).loss
            (loss * (len(y) / 64)).backward()
        halves.append({n: mod.weight.grad.detach().to("cpu", copy=True) for n, mod in mods.items()})
        model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    frozen, extended, raw = [], [], []
    for layer in spec:
        g1, g2 = (half[layer.name].to("cuda") for half in halves)
        noise = ((g1 - g2) / 2).square().mean()
        norm = mods[layer.name].weight.detach().square().sum().clamp_min(1e-20)
        for q, target in ((16, frozen), (min(128, layer.m, layer.n), extended)):
            _, sing, _ = torch.svd_lowrank((g1 + g2) / 2, q=q, niter=2)
            gains = (sing.square() - noise * max(layer.m, layer.n)).clamp_min(0) / norm
            target.append(LayerSpec(layer.name, layer.m, layer.n, layer.base_gains, gains.cpu().numpy(), 1))
        raw.append((sing.square() / norm).cpu().numpy())
    del model, halves
    torch.cuda.empty_cache()
    return frozen, extended, raw


def adapter_bytes(plan, shapes):
    return sum(4 * (m + n) * plan[name][1] for name, (m, n) in shapes.items())


def share_matched(discounted, raw, cap, target, shapes):
    """Largest greedy adapter allotment not above ``target`` bytes, by bisection on a global adapter-gain scale."""
    if target == 0:
        scaled = [LayerSpec(l.name, l.m, l.n, l.base_gains, np.zeros_like(l.adapter_gains), 1) for l in discounted]
        return qbraca.greedy_allocate_quant(scaled, cap, 4), 0.0
    ordered = [LayerSpec(l.name, l.m, l.n, l.base_gains, l.adapter_gains + 1e-6 * g, 1)
               for l, g in zip(discounted, raw)]

    def plan_at(log_scale):
        scale = 10.0 ** log_scale
        return qbraca.greedy_allocate_quant(
            [LayerSpec(l.name, l.m, l.n, l.base_gains, l.adapter_gains * scale, 1) for l in ordered], cap, 4)

    lo, hi = -12.0, 18.0
    best = (plan_at(lo), lo)
    for _ in range(40):
        mid = (lo + hi) / 2
        candidate = plan_at(mid)
        if adapter_bytes(candidate[0], shapes) <= target:
            lo = mid
            if adapter_bytes(candidate[0], shapes) >= adapter_bytes(best[0][0], shapes):
                best = (candidate, mid)
        else:
            hi = mid
    return best[0], best[1]


def dense_arm(method, shapes, cap):
    """Dense q-bit / NF4 base with the largest uniform LoRA rank that fits; None if the base alone exceeds the cap."""
    bits = 3 if method.endswith("q3") or method == "dense_q3_lora" else 4
    if method == "nf4_lora":
        base = sum((m * n + 1) // 2 + 4 * math.ceil(m * n / 64) + 64 for m, n in shapes.values())
    else:
        base = sum(qbraca.dense_bytes(m, n, bits) for m, n in shapes.values())
    unit = sum(4 * (m + n) for m, n in shapes.values())
    if base + unit > cap:
        return None, base + unit, bits
    r = min((cap - base) // unit, min(min(s) for s in shapes.values()))
    return {name: (0, int(r), True) for name in shapes}, base + r * unit, bits


def fit(task, decomp, plan, train, validation, seed, method="lowrank", bits=4):
    model = task.fresh(seed, full_gpu=False)
    for name, layer in task.eligible(model).items():
        k, r, dense = plan[name]
        model.set_submodule(name, RegimeLinear(layer, decomp[name], k, r, dense, method, bits))
    model.to("cuda")
    head = [p for h in HEADS[task.name] for p in getattr(model, h).parameters()]
    adapter = [p for n, p in model.named_parameters() if n.endswith((".a", ".b"))]
    groups = [{"params": head, "lr": .001}] + ([{"params": adapter, "lr": .0003}] if adapter else [])
    opt = torch.optim.AdamW(groups)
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


def main():
    from transformers import __version__ as tf_version
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(SEEDS), required=True)
    ap.add_argument("--smoke", action="store_true", help="one seed, size 200, cap 10 percent, for a setup check")
    ap.add_argument("--caps", help="comma-separated caps for a --smoke check (default 0.10)")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    out = ROOT_OUT / args.model
    out.mkdir(parents=True, exist_ok=True)
    task = Task(args.model)
    frames, hashes = project_inputs()
    test = encode(frames["test"], task.tokenizer)
    shapes, spec, decomp = {}, [], {}
    for name, module in task.eligible(task.source).items():
        weight = module.weight.detach().to("cuda")
        u, s, v = torch.linalg.svd(weight, full_matrices=False)
        decomp[name] = ((u * s).cpu(), v.cpu())
        m, n = weight.shape
        shapes[name] = (m, n)
        spec.append(LayerSpec(name, m, n, ((s * s) / (s * s).sum()).cpu().numpy(), np.empty(0), 1))
    eligible_values = sum(m * n for m, n in shapes.values())
    fixed = 4 * (sum(p.numel() for p in task.source.parameters()) - eligible_values)
    seeds, sizes, caps = SEEDS[args.model], SIZES, CAPS
    if args.smoke:
        seeds, sizes = seeds[:1], (200,)
        caps = tuple(float(c) for c in args.caps.split(",")) if args.caps else (.10,)
    atomic_json(out / "design.json", dict(
        amendment="2.6", model=args.model, fixed_bytes=fixed, eligible_values=eligible_values,
        layers={k: list(v) for k, v in shapes.items()}, torch=torch.__version__, transformers=tf_version,
        gpu=torch.cuda.get_device_name(0), checkpoint_sha256=task.checkpoint_sha, dataset_sha256=hashes,
        seeds=seeds, sizes=sizes, caps=caps, ratios=RATIOS, smoke=args.smoke))
    for seed in seeds:
        validation_ix, train_ix = split(frames["train"], seed)
        atomic_json(out / f"split_{seed}.json",
                    dict(validation=validation_ix.tolist(), train={n: i.tolist() for n, i in train_ix.items()}))
        validation = encode(frames["train"].iloc[validation_ix], task.tokenizer)
        for size in sizes:
            work = [c for c in caps if not (out / f"cell_{seed}_{size}_{round(c * 1000)}.json").exists()]
            if not work:
                continue
            train = encode(frames["train"].iloc[train_ix[size]], task.tokenizer)
            clock = time.perf_counter()
            discounted, extended, raw = pilot(task, train, spec, seed)
            torch.cuda.synchronize()
            pilot_seconds = time.perf_counter() - clock
            atomic_json(out / f"pilot_{seed}_{size}.json",
                        [dict(name=l.name, frozen16=l.adapter_gains.tolist(), discounted128=e.adapter_gains.tolist(),
                              raw128=g.tolist()) for l, e, g in zip(discounted, extended, raw)])
            for fraction in work:
                cap = int(fraction * 4 * eligible_values)
                key = f"{seed}_{size}_{round(fraction * 1000)}"
                uniform = [(rho, qbraca.uniform_allocation_quant(spec, cap, rho, 4)) for rho in RATIOS]
                arms = [("base_only", "lowrank", 4, [(None, qbraca.greedy_allocate_quant(spec, cap, 4))]),
                        ("braca", "lowrank", 4, [(None, qbraca.greedy_allocate_quant(discounted, cap, 4))]),
                        ("validation", "lowrank", 4, uniform),
                        ("braca_share", "lowrank", 4,
                         [(rho, share_matched(extended, raw, cap, adapter_bytes(u[0], shapes), shapes)[0])
                          for rho, u in uniform])]
                for arm in DENSE_ARMS:
                    plan, used, bits = dense_arm(arm, shapes, cap)
                    method = {"nf4_lora": "nf4"}.get(arm, "loftq" if arm.startswith("loftq") else "dense")
                    arms.append((arm, method, bits, [(None, (plan, used))] if plan is not None else used))
                outcome = []
                for arm, method, bits, candidates in arms:
                    row = dict(model=args.model, seed=seed, size=size, cap=fraction, method=arm, bits=bits,
                               cap_bytes=cap + fixed)
                    if not isinstance(candidates, list):
                        outcome.append(dict(row, status="infeasible", minimum_bytes=int(candidates) + fixed))
                        continue
                    start = time.perf_counter()
                    best = None
                    for ratio, (plan, used) in candidates:
                        if method == "lowrank":
                            recomputed = sum(qbraca.layer_bytes(m, n, *plan[name], 4) for name, (m, n) in shapes.items())
                            assert recomputed == used, (arm, recomputed, used)
                        assert used <= cap, (arm, used, cap)
                        acc, model = fit(task, decomp, plan, train, validation, seed, method, bits)
                        # The selected candidate waits in CPU memory so only one model is on the GPU at a time.
                        if best is None or acc > best[0]:
                            best = None
                            best = (acc, model.cpu(), ratio, plan, used)
                        del model
                        gc.collect()
                        torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start + (pilot_seconds if arm.startswith("braca") else 0)
                    val, model, ratio, plan, used = best
                    model.to("cuda")
                    acc, f1 = evaluate(model, test)
                    outcome.append(dict(row, status="ok", val_acc=val, test_acc=acc, macro_f1=f1,
                                        bytes=int(used) + fixed, adapter_bytes=adapter_bytes(plan, shapes),
                                        ratio=ratio, candidates=len(candidates), seconds=elapsed,
                                        plan=json.dumps(plan, sort_keys=True)))
                    del best, model
                    gc.collect()
                    torch.cuda.empty_cache()
                atomic_json(out / f"cell_{key}.json", outcome)
                rows = [r for f in sorted(out.glob("cell_*.json")) for r in json.loads(f.read_text(encoding="utf-8"))]
                pd.DataFrame(rows).to_csv(out / "runs.part", index=False)
                (out / "runs.part").replace(out / "runs.csv")
                print(key, [(r["method"], round(r["test_acc"], 4) if "test_acc" in r else r["status"])
                            for r in outcome], flush=True)


if __name__ == "__main__":
    main()
