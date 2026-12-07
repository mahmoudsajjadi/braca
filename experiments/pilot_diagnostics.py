"""Exploratory pilot diagnostics after amendment 2.6 (registered in private/handoff_2026-12-06/PILOT_DIAGNOSTICS.md).

Pilots write to results/pilots/<pilot>/ and never to the main result tables.
Usage: python experiments/pilot_diagnostics.py --pilot p1_text | p1_cifar | p2 | p3 | p4 | report
"""
from __future__ import annotations

import argparse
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
from braca.adalora import AdaLoRAConv2d, ByteRankAllocator, adapter_values, orth_penalty
from braca.allocation import LayerSpec
from precision_bound import predicted_sq_error
from task_shift import atomic_json, project_inputs, sha
from task_shift_regimes import RegimeLinear, adapter_bytes, batches, share_matched, split as agnews_split

ROOT = Path(__file__).resolve().parents[1]
SMOKE = os.environ.get("PILOT_SMOKE_DIR")  # setup check only: one seed, size 200, output outside the results tree
OUT = Path(SMOKE) if SMOKE else ROOT / "results/pilots"
REGIMES = ROOT / "results/upgrade/task_shift_regimes/distilbert/runs.csv"
SEEDS = (7001,) if SMOKE else (7001, 7002)
SIZES = (200,) if SMOKE else (200, 500)
RATIOS = (0., .125, .25, .5)
ATTENTION = ("q_lin", "k_lin", "v_lin", "out_lin", "q_proj", "k_proj", "v_proj", "o_proj")
STOP_AT = os.environ.get("BRACA_STOP_AT")  # "YYYY-MM-DD HH:MM": start no new cell after this local time


def past_deadline():
    if not STOP_AT:
        return False
    from datetime import datetime
    return datetime.now() >= datetime.strptime(STOP_AT, "%Y-%m-%d %H:%M")


# ----------------------------------------------------------------------------------------------- text task setup
class TextTask:
    """model: distilbert (SST-2 fine-tuned encoder), distilbert_base (pretrained encoder) or decoder (Qwen2.5-0.5B)."""

    def __init__(self, dataset, model="distilbert"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.dataset, self.model_name = dataset, model
        local = CACHE / "upgrade" / model
        self.text = "text"
        if dataset == "agnews":
            self.frames, self.hashes = project_inputs()
            self.classes, self.pairs, self.max_length = 4, False, 96
        elif dataset == "mrpc":
            folder = CACHE / "upgrade/mrpc"
            files = {k: folder / f"{k}-00000-of-00001.parquet" for k in ("train", "test")}
            self.frames = {k: pd.read_parquet(f) for k, f in files.items()}
            self.hashes = {f.name: sha(f) for f in files.values()}
            self.classes, self.pairs, self.max_length = 2, True, 128
        elif dataset == "sst2":
            folder = CACHE / "upgrade/sst2"
            files = {"train": folder / "train-00000-of-00001.parquet", "test": folder / "validation-00000-of-00001.parquet"}
            self.frames = {k: pd.read_parquet(f) for k, f in files.items()}
            self.hashes = {f.name: sha(f) for f in files.values()}
            self.classes, self.pairs, self.max_length, self.text = 2, False, 96, "sentence"
        else:
            raise ValueError(dataset)
        self.tokenizer = AutoTokenizer.from_pretrained(local, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        self.source = AutoModelForSequenceClassification.from_pretrained(
            local, local_files_only=True, num_labels=self.classes, ignore_mismatched_sizes=True,
            dtype=torch.float32).to("cuda")
        self.source.config.pad_token_id = self.tokenizer.pad_token_id
        self.source.requires_grad_(False)
        self.trunk = "model" if model == "decoder" else "distilbert"
        self.heads = ("score",) if model == "decoder" else ("pre_classifier", "classifier")
        self.checkpoint_sha = sha(local / "model.safetensors")

    def split(self, seed, sizes=SIZES):
        if self.dataset == "agnews":
            return agnews_split(self.frames["train"], seed)
        rng = np.random.default_rng(seed)
        labels = self.frames["train"].label.to_numpy()
        by_label = [rng.permutation(np.flatnonzero(labels == c)) for c in range(self.classes)]
        validation = np.concatenate([v[:128] for v in by_label])
        train = {n: rng.permutation(np.concatenate([v[128:128 + n // self.classes] for v in by_label])) for n in sizes}
        return validation, train

    def encode(self, frame):
        if self.pairs:
            ids = self.tokenizer(frame.sentence1.tolist(), frame.sentence2.tolist(), max_length=self.max_length,
                                 padding="max_length", truncation=True, return_tensors="pt")
        else:
            ids = self.tokenizer(frame[self.text].tolist(), max_length=self.max_length, padding="max_length",
                                 truncation=True, return_tensors="pt")
        return ids.input_ids.to("cuda"), ids.attention_mask.to("cuda"), torch.tensor(frame.label.to_numpy(), device="cuda")

    def eligible(self, model):
        trunk = getattr(model, self.trunk)
        return {f"{self.trunk}.{n}": m for n, m in trunk.named_modules() if isinstance(m, nn.Linear)}

    def fresh(self, seed):
        torch.manual_seed(seed)
        model = copy.deepcopy(self.source)
        model.requires_grad_(False)
        for name in self.heads:
            getattr(model, name).reset_parameters()
            getattr(model, name).requires_grad_(True)
        return model


@torch.no_grad()
def evaluate(model, data, classes):
    model.eval()
    counts = torch.zeros(classes * classes, device="cuda")
    for x, mask, y in batches(data, torch.arange(len(data[2]), device="cuda"), 64):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(input_ids=x, attention_mask=mask).logits.argmax(1)
        counts += torch.bincount(y * classes + pred, minlength=classes * classes)
    matrix = counts.view(classes, classes)
    tp = matrix.diag()
    return float(tp.sum() / matrix.sum()), float((2 * tp / (matrix.sum(1) + matrix.sum(0)).clamp_min(1)).mean())


class AdaLoRALinear(AdaLoRAConv2d):
    """AdaLoRA triplets P diag(lambda) Q on a linear layer over a frozen base (shapes kept 4-D for the allocator)."""

    def __init__(self, base, m, n, r0, seed, init_std=0.02):
        nn.Module.__init__(self)
        self.base, self.m, self.n, self.r0 = base, m, n, r0
        g = torch.Generator().manual_seed(seed)
        self.Q = nn.Parameter((torch.randn(r0, n, 1, 1, generator=g) * init_std).cuda())
        self.lam = nn.Parameter(torch.zeros(r0, device="cuda"))
        self.P = nn.Parameter((torch.randn(m, r0, 1, 1, generator=g) * init_std).cuda())

    def forward(self, x):
        a = F.linear(x, self.Q.view(self.r0, self.n))
        return self.base(x) + F.linear(a * self.lam, self.P.view(self.m, self.r0))


def fit(task, decomp, plan, train, validation, seed, adalora=None, epochs=3, adapter_lr=.0003):
    """2.1/2.6 training. ``plan`` values are (k, r, dense) or (k, r, dense, bits). ``adalora`` = (r0, target values)."""
    model = task.fresh(seed)
    for i, (name, layer) in enumerate(task.eligible(model).items()):
        k, r, dense, *bits = plan[name]
        bits = bits[0] if bits else 4
        if adalora is None:
            model.set_submodule(name, RegimeLinear(layer, decomp[name], k, r, dense, "lowrank", bits))
        else:
            base = RegimeLinear(layer, decomp[name], k, 0, dense, "lowrank", bits)
            model.set_submodule(name, AdaLoRALinear(base, layer.out_features, layer.in_features, adalora[0], seed + i))
    head = [p for h in task.heads for p in getattr(model, h).parameters()]
    adapter = [p for n, p in model.named_parameters() if n.endswith((".a", ".b", ".P", ".Q", ".lam"))]
    opt = torch.optim.AdamW([{"params": head, "lr": .001}] + ([{"params": adapter, "lr": adapter_lr}] if adapter else []))
    steps = epochs * math.ceil(len(train[2]) / 32)
    allocator = ByteRankAllocator(model, adalora[1], steps, int(.1 * steps), int(.3 * steps)) if adalora else None
    g = torch.Generator(device="cuda").manual_seed(seed)
    model.train()
    step = 0
    for _ in range(epochs):
        order = torch.randperm(len(train[2]), generator=g, device="cuda")
        for x, mask, y in batches(train, order, 32):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, attention_mask=mask, labels=y).loss
            if allocator:
                loss = loss + .1 * orth_penalty(model)
            loss.backward()
            opt.step()
            step += 1
            if allocator:
                allocator.step(step)
    stored = 4 * adapter_values(model) if allocator else None
    accuracy, _ = evaluate(model, validation, task.classes)
    return accuracy, model, stored


# ------------------------------------------------------------------------------------------------------- pricing
def pricing(layers, grads_fn, spec, nhalf, ranks=128):
    """Frozen (2.1, rank 16), extended (rank 128), raw, Fisher (a) and SNR (b) specs from half gradients.
    ``layers``: {name: (U, s, V)} pretrained SVD; ``grads_fn(name)`` -> (g1, g2) on the GPU."""
    out = {key: [] for key in ("frozen", "extended", "fisher", "snr")}
    raw = []
    for L in spec:
        U, s, V = layers[L.name]
        g1, g2 = grads_fn(L.name)
        G, D = (g1 + g2) / 2, (g1 - g2) / 2
        nu = D.square().mean()
        floor = nu * max(L.m, L.n)
        norm_w = (U * s) @ V
        norm_w = norm_w.square().sum().clamp_min(1e-20)
        _, s16, _ = torch.svd_lowrank(G, q=16, niter=2)
        P, sig, Q = torch.svd_lowrank(G, q=min(ranks, L.m, L.n), niter=2)
        out["frozen"].append(LayerSpec(L.name, L.m, L.n, L.base_gains, ((s16.square() - floor).clamp_min(0) / norm_w).cpu().numpy(), 1))
        disc = (sig.square() - floor).clamp_min(0)
        out["extended"].append(LayerSpec(L.name, L.m, L.n, L.base_gains, (disc / norm_w).cpu().numpy(), 1))
        raw.append((sig.square() / norm_w).cpu().numpy())
        curvature = G.square() + 2 * nhalf * D.square()
        base_f = .5 * s.square() * (U.square() * (curvature @ V.square().T)).sum(0)
        adapter_curv = (P.square() * (curvature @ Q.square())).sum(0).clamp_min(1e-30)
        out["fisher"].append(LayerSpec(L.name, L.m, L.n, base_f.double().cpu().numpy(),
                                       (disc / (2 * adapter_curv)).double().cpu().numpy(), 1))
        energy = G.square().sum().clamp_min(1e-30)
        snr = (energy / (nu * L.m * L.n).clamp_min(1e-30) - 1).clamp_min(0)
        out["snr"].append(LayerSpec(L.name, L.m, L.n, L.base_gains,
                                    (snr / (1 + snr) * disc / energy).double().cpu().numpy(), 1))
    return out, raw


def text_pilot_grads(task, train, seed):
    """2.1 half-pilot: first 64 examples of each half, mean loss gradients of every eligible weight."""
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
    del model
    torch.cuda.empty_cache()
    return lambda name: (halves[0][name].to("cuda"), halves[1][name].to("cuda"))


def text_setup(task):
    layers, spec, decomp, shapes = {}, [], {}, {}
    for name, module in task.eligible(task.source).items():
        W = module.weight.detach()
        u, s, v = torch.linalg.svd(W, full_matrices=False)
        layers[name], decomp[name], shapes[name] = (u, s, v), (u * s, v), tuple(W.shape)
        spec.append(LayerSpec(name, *W.shape, ((s * s) / (s * s).sum()).cpu().numpy(), np.empty(0), 1))
    eligible_values = sum(m * n for m, n in shapes.values())
    fixed = 4 * (sum(p.numel() for p in task.source.parameters()) - eligible_values)
    return layers, spec, decomp, shapes, eligible_values, fixed


def lowrank_bytes(plan, shapes):
    return sum(qbraca.layer_bytes(m, n, *plan[name][:3], plan[name][3] if len(plan[name]) > 3 else 4)
               for name, (m, n) in shapes.items())


def attention_plan(spec, shapes, cap, target):
    att = [n for n in shapes if n.split(".")[-1] in ATTENTION]
    unit = sum(4 * (shapes[n][0] + shapes[n][1]) for n in att)
    r = min(int(target // unit), min(min(shapes[n]) for n in att))
    base, _ = qbraca.greedy_allocate_quant(spec, cap - r * unit, 4)
    return {n: (base[n][0], r if n in att else 0, base[n][2]) for n in shapes}


def mixed_plan(plan, layers, shapes):
    """Per-layer 4-bit low-rank, 3-bit low-rank or dense 3-bit at the same base bytes, by lower predicted error."""
    out = {}
    for name, (k, r, dense) in plan.items():
        m, n = shapes[name]
        if dense or k == 0:
            out[name] = (k, r, dense, 4)
            continue
        U, s, V = (t.double().cpu().numpy() for t in layers[name])
        base = qbraca.base_unit_bytes(m, n, 4) * k
        tail = lambda kk: float(np.sum(s[kk:] ** 2))
        options = [((k, r, False, 4), predicted_sq_error(U, s, V, k, 4, tail(k)))]
        k3 = min(base // qbraca.base_unit_bytes(m, n, 3), qbraca.dense_cap_q(m, n, 3), len(s))
        if k3 > 0:
            options.append(((k3, r, False, 3), predicted_sq_error(U, s, V, k3, 3, tail(k3))))
        if qbraca.dense_bytes(m, n, 3) <= base:
            W = (U * s) @ V
            step = np.abs(W).max(axis=1) / 3
            options.append(((0, r, True, 3), float(np.sum(n * step ** 2 / 12))))
        out[name] = min(options, key=lambda o: o[1])[0]
    return out


# ------------------------------------------------------------------------------------------------------- runners
def run_text(pilot, dataset, caps, arms, model="distilbert", seeds=None, sizes=None, out_root=None, epochs=3,
             adalora_lrs=(.0003,), tag=None):
    seeds, sizes, model_name = seeds or SEEDS, sizes or SIZES, model
    out = (out_root or OUT) / pilot
    out.mkdir(parents=True, exist_ok=True)
    tag = tag or dataset
    task = TextTask(dataset, model)
    layers, spec, decomp, shapes, eligible_values, fixed = text_setup(task)
    test = task.encode(task.frames["test"])
    atomic_json(out / f"design_{tag}.json", dict(pilot=pilot, dataset=dataset, model=model, caps=caps, arms=arms,
                                                seeds=seeds, sizes=sizes, epochs=epochs, adalora_lrs=adalora_lrs,
                                                fixed_bytes=fixed, eligible_values=eligible_values,
                                                checkpoint_sha256=task.checkpoint_sha, dataset_sha256=task.hashes,
                                                torch=torch.__version__))
    for seed in seeds:
        validation_ix, train_ix = task.split(seed, sizes)
        validation = task.encode(task.frames["train"].iloc[validation_ix])
        for size in sizes:
            todo = [c for c in caps if not (out / f"cell_{tag}_{seed}_{size}_{round(c * 1000)}.json").exists()]
            if not todo or past_deadline():
                continue
            train = task.encode(task.frames["train"].iloc[train_ix[size]])
            clock = time.perf_counter()
            grads = text_pilot_grads(task, train, seed)
            specs, raw = pricing(layers, grads, spec, 64)
            del grads
            torch.cuda.empty_cache()
            pilot_seconds = time.perf_counter() - clock
            for cap_frac in todo:
                cap = int(cap_frac * 4 * eligible_values)
                uniform = [(rho, qbraca.uniform_allocation_quant(spec, cap, rho, 4)) for rho in RATIOS]
                rows = []
                for arm in arms:
                    adalora = {}
                    if arm in ("braca_fisher", "braca_snr", "braca_frozen"):
                        key = {"braca_fisher": "fisher", "braca_snr": "snr", "braca_frozen": "frozen"}[arm]
                        candidates = [(None, qbraca.greedy_allocate_quant(specs[key], cap, 4)[0])]
                    elif arm == "base_only":
                        candidates = [(None, qbraca.greedy_allocate_quant(spec, cap, 4)[0])]
                    elif arm == "validation":
                        candidates = [(rho, p) for rho, (p, _) in uniform]
                    elif arm == "braca_share":
                        candidates = [(rho, share_matched(specs["extended"], raw, cap, adapter_bytes(p, shapes), shapes)[0][0])
                                      for rho, (p, _) in uniform]
                    elif arm == "braca_mixed":
                        candidates = [(rho, mixed_plan(share_matched(specs["extended"], raw, cap, adapter_bytes(p, shapes),
                                                                     shapes)[0][0], layers, shapes)) for rho, (p, _) in uniform]
                    elif arm == "attention_only":
                        candidates = [(rho, attention_plan(spec, shapes, cap, adapter_bytes(p, shapes)))
                                      for rho, (p, _) in uniform if rho > 0]
                    elif arm == "adalora":
                        candidates = []
                        for rho, (p, _) in uniform:
                            if rho == 0:
                                continue
                            r_uniform = max(v[1] for v in p.values())
                            base = {n: (v[0], 0, v[2]) for n, v in p.items()}
                            for lr in adalora_lrs:
                                label = rho if len(adalora_lrs) == 1 else f"{rho}@{lr}"
                                candidates.append((label, base))
                                adalora[label] = (max(1, math.ceil(1.5 * r_uniform)), adapter_bytes(p, shapes) // 4, lr)
                    elif arm == "dense_q3_lora":
                        from task_shift_regimes import dense_arm
                        plan, _, _ = dense_arm("dense_q3_lora", shapes, cap)
                        if plan is None:
                            rows.append(dict(pilot=pilot, dataset=dataset, model=model_name, seed=seed, size=size, cap=cap_frac,
                                             method=arm, status="infeasible"))
                            continue
                        candidates = [(None, {n: (0, v[1], True, 3) for n, v in plan.items()})]
                    else:
                        raise ValueError(arm)
                    start, best = time.perf_counter(), None
                    for rho, plan in candidates:
                        used = lowrank_bytes(plan, shapes)
                        assert used <= cap, (arm, used, cap)
                        spec_ada = adalora.get(rho)
                        acc, model, stored = fit(task, decomp, plan, train, validation, seed,
                                                 spec_ada[:2] if spec_ada else None, epochs,
                                                 spec_ada[2] if spec_ada else .0003)
                        if stored is not None:
                            used += stored
                            assert used <= cap, (arm, used, cap)
                        if best is None or acc > best[0]:
                            best = (acc, model, rho, plan, used, stored)
                        del model
                    val, model, rho, plan, used, stored = best
                    acc, f1 = evaluate(model, test, task.classes)
                    if stored is not None:
                        kept = {f"{n}": int((mod.lam.detach() != 0).sum()) for n, mod in model.named_modules()
                                if isinstance(mod, AdaLoRALinear)}
                        plan = {n: (v[0], kept[n], v[2]) for n, v in plan.items()}
                    ab = stored if stored is not None else adapter_bytes(plan, shapes)
                    att = [v[1] for n, v in plan.items() if n.split(".")[-1] in ATTENTION]
                    mlp = [v[1] for n, v in plan.items() if n.split(".")[-1] not in ATTENTION]
                    rows.append(dict(pilot=pilot, dataset=dataset, model=model_name, seed=seed, size=size, cap=cap_frac,
                                     method=arm, status="ok", epochs=epochs,
                                     val_acc=val, test_acc=acc, macro_f1=f1, ratio=rho, bytes=int(used) + fixed,
                                     cap_bytes=cap + fixed, adapter_bytes=ab,
                                     adapter_share=ab / cap, mean_r_attention=float(np.mean(att)),
                                     mean_r_mlp=float(np.mean(mlp)),
                                     n_3bit=sum(1 for v in plan.values() if len(v) > 3 and v[3] == 3),
                                     seconds=time.perf_counter() - start + (pilot_seconds if arm.startswith("braca") else 0),
                                     plan=json.dumps(plan, sort_keys=True)))
                    del best, model
                    torch.cuda.empty_cache()
                atomic_json(out / f"cell_{tag}_{seed}_{size}_{round(cap_frac * 1000)}.json", rows)
                print(pilot, tag, seed, size, cap_frac,
                      [(r["method"], round(r.get("test_acc", float("nan")), 4), round(r.get("adapter_share", 0), 3))
                       for r in rows], flush=True)
    collect(out)


def run_cifar(domain="cifar", seeds=(0, 1), caps=(.1,), arms=("braca_fisher", "braca_snr"), out_dir=None):
    """CIFAR-10-C (protocol 1.12 cells) or Speech Commands (protocol 1.14 cells) with one-pass pricing arms."""
    from cifar_adapt import B, DEV, LR_ADAPT, conv_names, dense_conv_values, fixed_values, get, recalibrate_bn, select_lr, DOMAIN
    from cifar_qbraca import q_build, q_storage
    out = out_dir or OUT / "p1_cifar"
    out.mkdir(parents=True, exist_ok=True)
    if domain == "cifar":
        from cifar_common import CORRUPTIONS, load_cifar10c, resnet18_cifar
        source = resnet18_cifar()
        source.load_state_dict(torch.load(CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt", map_location="cpu", weights_only=True))
        shifts = CORRUPTIONS
    else:
        from cifar_adapt import set_domain
        from speech_common import NOISES, SPEECH, SpeechCNN, accuracy, norm as speech_norm, shift, target_sets
        set_domain(speech_norm, shift, accuracy)
        manifest = json.loads((SPEECH / "manifest.json").read_text())
        source = SpeechCNN(len(manifest["words"]))
        source.load_state_dict(torch.load(SPEECH / "speech_cnn_seed0.pt", map_location="cpu", weights_only=True))
        shifts = NOISES
    source.eval()
    names = conv_names(source)
    fixed = fixed_values(source) * B
    for seed in ((0,) if SMOKE else seeds):
        for corruption in (shifts[:1] if SMOKE else shifts):
            paths = {c: out / f"cell_{corruption}_{seed}{'' if c == .1 else f'_{round(c * 1000)}'}.json" for c in caps}
            if all(p.exists() for p in paths.values()) or past_deadline():
                continue
            if domain == "cifar":
                torch.manual_seed(seed)
                x, y = load_cifar10c(corruption, 5, DEV)
                pool = torch.randperm(5000, generator=torch.Generator().manual_seed(seed))[:1000].to(DEV)
                d = dict(xtr=x[pool], ytr=y[pool], xva=x[5000:6000], yva=y[5000:6000], xte=x[6000:10000], yte=y[6000:10000])
                del x, y
            else:
                raw_sets = target_sets(corruption, DEV)
                pool = torch.randperm(len(raw_sets["xpool"]), generator=torch.Generator().manual_seed(seed))[:1000].to(DEV)
                d = dict(xtr=raw_sets["xpool"][pool], ytr=raw_sets["ypool"][pool], xva=raw_sets["xva"], yva=raw_sets["yva"],
                         xte=raw_sets["xte"], yte=raw_sets["yte"])
                del raw_sets
                torch.manual_seed(seed)
            ref = copy.deepcopy(source).to(DEV)
            recalibrate_bn(ref, d["xtr"])
            ref.eval()
            for p in ref.parameters():
                p.requires_grad_(False)
            for n in names:
                get(ref, n).weight.requires_grad_(True)
            halves = []
            for part in torch.arange(1000, device=DEV).chunk(2):
                ref.zero_grad(set_to_none=True)
                for idx in part.split(250):
                    loss = F.cross_entropy(ref(DOMAIN["norm"](d["xtr"][idx])), d["ytr"][idx])
                    (loss * len(idx) / len(part)).backward()
                halves.append({n: get(ref, n).weight.grad.detach().view(get(ref, n).weight.shape[0], -1).clone() for n in names})
            layers, spec = {}, []
            for n in names:
                W = get(source, n).weight.detach().float().to(DEV).view(get(source, n).weight.shape[0], -1)
                u, s, v = torch.linalg.svd(W, full_matrices=False)
                layers[n] = (u, s, v)
                spec.append(LayerSpec(n, *W.shape, ((s * s) / (s * s).sum()).cpu().numpy(), np.empty(0), 1))
            specs, _ = pricing(layers, lambda n: (halves[0][n], halves[1][n]), spec, 500)
            del ref, halves
            for cap_frac, path in paths.items():
                if path.exists():
                    continue
                alloc = int(cap_frac * dense_conv_values(source) * B)
                rows = []
                for arm in arms:
                    key = {"braca_fisher": "fisher", "braca_snr": "snr"}[arm]
                    plan, used = qbraca.greedy_allocate_quant(specs[key], alloc, 4)
                    assert q_storage(source, plan, 4) == used + fixed <= alloc + fixed
                    res = select_lr(lambda: q_build(source, plan, 4), d, LR_ADAPT, 20)
                    ab = sum(4 * (L.m + L.n) * plan[L.name][1] for L in spec)
                    rows.append(dict(pilot=out.name, domain=domain, corruption=corruption, seed=seed, cap=cap_frac,
                                     method=arm, status="ok", bytes=used + fixed, cap_bytes=alloc + fixed, adapter_bytes=ab,
                                     adapter_share=ab / alloc, plan=json.dumps(plan, sort_keys=True), **res))
                    torch.cuda.empty_cache()
                atomic_json(path, rows)
                print(path.stem, [(r["method"], round(r["test_acc"], 4), round(r["adapter_share"], 3)) for r in rows], flush=True)
            del d
            torch.cuda.empty_cache()
    collect(out)


def collect(out):
    rows = [r for f in sorted(out.glob("cell_*.json")) for r in json.loads(f.read_text(encoding="utf-8"))]
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)


# -------------------------------------------------------------------------------------------------------- report
def report():
    regimes = pd.read_csv(REGIMES)
    regimes = regimes[(regimes.status == "ok") & regimes.seed.isin(SEEDS) & regimes["size"].isin(SIZES)]
    regimes = regimes.assign(dataset="agnews", method=regimes.method.replace({"braca": "braca_frozen"}))
    dense = regimes[regimes.method.isin(["dense_q3_lora", "loftq4_q3", "dense_q4_lora", "nf4_lora", "loftq4_q4"])]
    best_dense = dense.groupby(["dataset", "seed", "size", "cap"]).test_acc.max().rename("best_dense").reset_index()
    frames = [regimes[["dataset", "seed", "size", "cap", "method", "test_acc", "adapter_bytes"]]]
    for p in ("p1_text", "p2", "p3", "p4"):
        f = OUT / p / "runs.csv"
        if f.exists():
            frames.append(pd.read_csv(f)[["dataset", "seed", "size", "cap", "method", "test_acc", "adapter_bytes"]])
    allrows = pd.concat(frames).drop_duplicates(["dataset", "seed", "size", "cap", "method"], keep="last")
    wide = allrows.pivot_table(index=["dataset", "size", "cap", "seed"], columns="method", values="test_acc")
    wide = wide.join(best_dense.set_index(["dataset", "seed", "size", "cap"]).reorder_levels(["dataset", "size", "cap", "seed"]))
    contrasts = [("braca_fisher", "braca_share"), ("braca_snr", "braca_share"), ("braca_fisher", "validation"),
                 ("braca_snr", "validation"), ("braca_share", "validation"), ("braca_share", "attention_only"),
                 ("braca_share", "adalora"), ("braca_mixed", "braca_share"), ("braca_mixed", "best_dense"),
                 ("braca_share", "best_dense"), ("braca_frozen", "validation")]
    lines = ["| dataset | N | cap | contrast | seed diffs (pp) | mean (pp) |", "|---|---|---|---|---|---|"]
    table = []
    for (ds, size, cap), g in wide.groupby(level=["dataset", "size", "cap"]):
        for a, b in contrasts:
            if a in g and b in g:
                d = (g[a] - g[b]).dropna() * 100
                if len(d):
                    table.append(dict(dataset=ds, size=size, cap=cap, contrast=f"{a} - {b}", diffs=list(d.round(2)), mean=d.mean()))
                    lines.append(f"| {ds} | {size} | {cap:g} | {a} - {b} | {', '.join(f'{v:+.2f}' for v in d)} | {d.mean():+.2f} |")
    cif = OUT / "p1_cifar/runs.csv"
    if cif.exists():
        c = pd.read_csv(cif)
        qb = pd.read_csv(ROOT / "results/cifar/qbase/runs_sev5_n1000.csv")
        qb = qb[(qb.method == "validation_ratio_q4") & (qb.budget_frac.round(3) == .1) & qb.seed.isin([0, 1])]
        merged = c.merge(qb[["corruption", "seed", "test_acc"]].rename(columns={"test_acc": "validation"}), on=["corruption", "seed"])
        lines += ["", "| CIFAR-10-C 10% | arm | mean adapter share | mean diff vs validation (pp) | W/T/L |", "|---|---|---|---|---|"]
        for arm, g in merged.groupby("method"):
            d = (g.test_acc - g.validation) * 100
            lines.append(f"| | {arm} | {g.adapter_share.mean():.3f} | {d.mean():+.2f} | "
                         f"{(d > .1).sum()}/{(d.abs() <= .1).sum()}/{(d < -.1).sum()} |")
    pd.DataFrame(table).to_csv(OUT / "report.csv", index=False)
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True, choices=("p1_text", "p1_cifar", "p2", "p3", "p4", "report"))
    a = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    if a.pilot == "p1_text":
        run_text("p1_text", "agnews", (.05, .08), ["braca_fisher", "braca_snr"])
    elif a.pilot == "p1_cifar":
        run_cifar()
    elif a.pilot == "p2":
        run_text("p2", "agnews", (.05, .08), ["attention_only", "adalora"])
    elif a.pilot == "p3":
        run_text("p3", "agnews", (.08, .10), ["braca_mixed"])
    elif a.pilot == "p4":
        run_text("p4", "mrpc", (.05, .08), ["base_only", "braca_frozen", "validation", "braca_share", "braca_fisher", "braca_snr"])
    else:
        report()


if __name__ == "__main__":
    main()
