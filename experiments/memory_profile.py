"""Storage, memory and latency accounting for the ResNet-18 plans (protocol section `memory`).

For each representation: analytical stored bytes by component, serialized checkpoint size, peak CUDA memory
(inference batch 1 and 64; one adaptation step at batch 128 with Adam), and latency (median and IQR) on the GPU
and on one CPU thread. Factorized inference is compared with merged dense inference. Hardware is a desktop
(RTX 4070 12 GB, Core i7-14700F); these are not embedded-device measurements.

Usage: python experiments/memory_profile.py
"""
from __future__ import annotations

import copy
import io
import json
import pathlib
import platform
import sys

import numpy as np
import psutil
import torch
import torch.nn as nn

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
from braca import allocation, memory  # noqa: E402
from braca.adapters import BudgetedConv2d  # noqa: E402
from cifar_adapt import build, conv_names, dense_conv_values, fixed_values, get, storage_bytes  # noqa: E402
from cifar_common import CACHE, norm, resnet18_cifar  # noqa: E402


def base_specs(source):
    specs = []
    for n in conv_names(source):
        W = get(source, n).weight.detach().float().view(get(source, n).weight.shape[0], -1).numpy().astype(float)
        sv = np.linalg.svd(W, compute_uv=False)
        specs.append(allocation.LayerSpec(n, W.shape[0], W.shape[1], sv ** 2, np.zeros(0), min_base_rank=1))
    return specs


def merged_copy(model):
    """Replace every BudgetedConv2d by a dense nn.Conv2d with the merged weight (materialized)."""
    m = copy.deepcopy(model)
    for name, mod in list(m.named_modules()):
        if isinstance(mod, BudgetedConv2d):
            with torch.no_grad():
                if mod.base_mode == "lowrank":
                    W = (mod.U.view(mod.m, -1) @ mod.V.view(mod.k, -1)) if mod.k > 0 else torch.zeros(mod.m, mod.n, device=mod.U.device)
                elif mod.base_mode == "dense":
                    W = mod.Wd.view(mod.m, -1).clone()
                else:
                    W = mod.Ws.view(mod.m, -1).clone()
                if mod.r > 0:
                    W = W + mod.scale * mod.B.view(mod.m, mod.r) @ mod.A.view(mod.r, -1)
            conv = nn.Conv2d(mod.cin, mod.m, mod.ksize, mod.stride, mod.padding, mod.dilation, bias=mod.bias is not None)
            conv.weight.data = W.view(mod.m, mod.cin, *mod.ksize).float()
            if mod.bias is not None:
                conv.bias.data = mod.bias.data.clone()
            parent = m
            parts = name.split(".")
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], conv.to(W.device))
    return m


def serialized(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def profile(model, label, x1, x64, x128, y128, rows):
    dev = "cuda"
    model = model.to(dev).eval()
    r = dict(representation=label, serialized_bytes=serialized(model),
             trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
    with torch.no_grad():
        for bs, x in ((1, x1), (64, x64)):
            r[f"gpu_peak_infer_b{bs}"] = memory.measure_peak_cuda(lambda: model(x))["peak_minus_baseline_bytes"]
            r.update({f"gpu_lat_b{bs}_{k}": v for k, v in memory.measure_latency(lambda: model(x), 20, 100, cuda=True).items()
                      if k.endswith("ms")})
    # one adaptation step (Adam) on trainable params
    params = [p for p in model.parameters() if p.requires_grad]
    if params:
        opt = torch.optim.Adam(params, lr=1e-4)
        model.train()

        def step():
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(x128), y128).backward()
            opt.step()
        step()  # allocate optimizer state
        r["gpu_peak_train_step_b128"] = memory.measure_peak_cuda(step)["peak_minus_baseline_bytes"]
        r["gpu_allocated_after_train_bytes"] = int(torch.cuda.memory_allocated())
        model.eval()
        del opt
    cpu = copy.deepcopy(model).cpu().eval()
    torch.set_num_threads(1)
    with torch.no_grad():
        r.update({f"cpu1_lat_b1_{k}": v for k, v in memory.measure_latency(lambda: cpu(x1.cpu()), 10, 50).items() if k.endswith("ms")})
    rows.append(r)
    print({k: v for k, v in r.items()}, flush=True)
    torch.cuda.empty_cache()


def main():
    torch.manual_seed(0)
    source = resnet18_cifar()
    source.load_state_dict(torch.load(CACHE / "checkpoints" / "resnet18_cifar10_seed0.pt", map_location="cpu", weights_only=True))
    source.eval()
    x128 = norm(torch.randint(0, 256, (128, 3, 32, 32), dtype=torch.uint8, device="cuda"))
    y128 = torch.randint(0, 10, (128,), device="cuda")
    x1, x64 = x128[:1].contiguous(), x128[:64].contiguous()
    specs = base_specs(source)
    total_conv = dense_conv_values(source)
    rows, analytic = [], []
    dense_bytes = (sum(p.numel() for p in source.parameters()) + 4 * sum(m.num_features for m in source.modules() if isinstance(m, nn.BatchNorm2d))) * 4
    analytic.append(dict(representation="dense", budget_frac=np.nan, stored_bytes=dense_bytes))
    full = copy.deepcopy(source)
    for p in full.parameters():
        p.requires_grad_(True)
    profile(full, "dense (full fine-tuning)", x1, x64, x128, y128, rows)
    names = conv_names(source)
    plan_lora = {n: (0, 8, True) for n in names}
    profile(build(source, plan_lora), "dense + LoRA r=8", x1, x64, x128, y128, rows)
    for frac in (0.1, 0.2, 0.35):
        alloc = int(frac * total_conv * 4)
        pu = {n: tuple(v) for n, v in allocation.uniform_allocation(specs, alloc, 0.25).ranks.items()}
        m = build(source, pu)
        profile(m, f"low-rank base + adapter, budget {frac}", x1, x64, x128, y128, rows)
        profile(merged_copy(m), f"merged dense, budget {frac}", x1, x64, x128, y128, rows)
        pseq = {n: tuple(v) for n, v in allocation.sequential_allocation(specs, alloc, 4).ranks.items()}
        nnz = {}
        for sp in specs:
            k, r, dense = pseq[sp.name]
            nnz[sp.name] = memory.max_nnz_for_bytes(sp.m, sp.n, (sp.m * sp.n if dense else (sp.m + sp.n) * k) * 4)
        profile(build(source, pseq, "sparse", nnz), f"magnitude base (dense masked tensor) + LoRA r=4, budget {frac}", x1, x64, x128, y128, rows)
        # analytical breakdown
        for label, plan, mode, nz in (("low-rank base + adapter", pu, "lowrank", None), ("magnitude base + LoRA r=4", pseq, "sparse", nnz)):
            comp = {"base_values": 0, "base_indices_and_metadata": 0, "adapter_values": 0}
            for sp in specs:
                k, r, dense = plan[sp.name]
                if mode == "sparse":
                    c = memory.sparse_bytes(sp.m, sp.n, nz[sp.name])
                    comp["base_values"] += c.value_bytes
                    comp["base_indices_and_metadata"] += c.index_bytes + c.metadata_bytes
                else:
                    comp["base_values"] += (sp.m * sp.n if dense else (sp.m + sp.n) * k) * 4
                comp["adapter_values"] += (sp.m + sp.n) * r * 4
            trainable = sum((sp.m + sp.n) * plan[sp.name][1] for sp in specs) + fixed_values(source) - get(source, "conv1").weight.numel()
            analytic.append(dict(representation=label, budget_frac=frac, fixed_bytes=fixed_values(source) * 4, **comp,
                                 stored_bytes=storage_bytes(source, plan, mode, nz),
                                 adam_training_state_bytes=memory.training_state_bytes(trainable, "adam")["total"]))
    out = ROOT / "results" / "memory"
    out.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame(rows).to_csv(out / "measured.csv", index=False)
    pd.DataFrame(analytic).to_csv(out / "analytical.csv", index=False)
    (out / "hardware.json").write_text(json.dumps(dict(
        gpu=torch.cuda.get_device_name(0), cpu=platform.processor(), cpu_model="Intel Core i7-14700F",
        ram_gb=round(psutil.virtual_memory().total / 2 ** 30, 1), torch=torch.__version__, cuda=torch.version.cuda,
        precision="fp32 weights, fp32 compute (no autocast) for measurements", cpu_threads=1,
        warmup_gpu=20, reps_gpu=100, warmup_cpu=10, reps_cpu=50, os=platform.platform()), indent=1))


if __name__ == "__main__":
    main()
