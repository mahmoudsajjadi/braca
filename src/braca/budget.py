"""Budget calculator and model audit (method independent).

Analytical estimates only; they are labelled as such and never replace measurements.

Command line:
    python -m braca.budget --shape 512x4608 --budget-mib 2 --base-fraction 0.75 [--dtype fp16]
    python -m braca.budget --torchvision resnet18 --budget-frac 0.2 --adapter-rank 4

Python:
    from braca.budget import audit_model
    report = audit_model(model, trainable_only=False)
"""
from __future__ import annotations

import argparse
import json
import math

from .memory import BYTES, sparse_bytes, training_state_bytes


def split_for_matrix(m: int, n: int, budget_bytes: float, base_fraction: float, dtype: str = "fp32") -> dict:
    """Ranks that fit a byte budget for one m x n matrix with a given base share (factored storage,
    singular values absorbed). Reports whether dense storage would be cheaper than the base."""
    unit = (m + n) * BYTES[dtype]
    K = int(budget_bytes // unit)
    k = int(math.floor(base_fraction * K))
    r = K - k
    return {"shape": [m, n], "dtype": dtype, "budget_bytes": int(budget_bytes), "rank_budget_K": K, "base_rank_k": k,
            "adapter_rank_r": r, "used_bytes": K * unit, "dense_bytes": m * n * BYTES[dtype],
            "base_cheaper_dense": k * (m + n) > m * n, "max_useful_rank": min(m, n),
            "adapter_training_state_bytes_adam": training_state_bytes(r * (m + n), "adam", dtype)["total"],
            "note": "analytical estimate; excludes activations, framework overhead and other layers"}


def audit_model(model, optimizer: str = "adam", dtype_bytes: int | None = None) -> dict:
    """Unique tensor storage (shared tensors counted once), trainable parameters, buffers and the
    analytical optimizer-state cost of a PyTorch module."""
    seen = set()
    params = buffers = trainable = 0
    per_dtype = {}
    for t, is_param in [(p, True) for p in model.parameters()] + [(b, False) for b in model.buffers()]:
        key = (t.data_ptr(), t.numel(), str(t.dtype))
        if key in seen:
            continue
        seen.add(key)
        nb = t.numel() * (dtype_bytes or t.element_size())
        per_dtype[str(t.dtype)] = per_dtype.get(str(t.dtype), 0) + nb
        if is_param:
            params += nb
            if t.requires_grad:
                trainable += t.numel()
        else:
            buffers += nb
    states = {"sgd": 0, "momentum": 1, "adam": 2, "adamw": 2}[optimizer]
    bpe = dtype_bytes or 4
    return {"unique_parameter_bytes": params, "buffer_bytes": buffers, "stored_bytes": params + buffers,
            "trainable_parameters": trainable, "gradient_bytes": trainable * bpe,
            "optimizer_state_bytes": states * trainable * bpe, "bytes_by_dtype": per_dtype,
            "note": "analytical; activations and allocator overhead must be measured (braca.memory.measure_peak_cuda)"}


def _torchvision_plan(name: str, budget_frac: float, adapter_rank: int, dtype: str) -> dict:
    import torch.nn as nn
    import torchvision

    model = getattr(torchvision.models, name)(weights=None)
    layers = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear)) and getattr(m, "groups", 1) == 1]
    dense = sum(m.weight.numel() for _, m in layers) * BYTES[dtype]
    budget = budget_frac * dense
    reserve = sum((m.weight.shape[0] + m.weight[0].numel()) * adapter_rank for _, m in layers) * BYTES[dtype]
    rows = []
    for n, m in layers:
        mo, ni = m.weight.shape[0], m.weight[0].numel()
        share = (budget - reserve) * (mo * ni) / (dense / BYTES[dtype])
        k = max(0, int(share // ((mo + ni) * BYTES[dtype])))
        rows.append({"layer": n, "shape": [mo, ni], "base_rank_uniform_share": min(k, min(mo, ni)), "adapter_rank": adapter_rank})
    return {"model": name, "dense_weight_bytes": dense, "budget_bytes": budget, "adapter_reserve_bytes": reserve,
            "feasible": reserve <= budget, "layers": rows,
            "sparse_example_10pct_of_first_layer": sparse_bytes(*rows[0]["shape"], int(0.1 * rows[0]["shape"][0] * rows[0]["shape"][1])).__dict__,
            "note": "size-proportional base shares for illustration; use braca.allocation for budget-optimised plans"}


def main(argv=None):
    ap = argparse.ArgumentParser(description="BRaCA budget calculator (analytical)")
    ap.add_argument("--shape", help="m x n, e.g. 512x4608")
    ap.add_argument("--budget-mib", type=float)
    ap.add_argument("--base-fraction", type=float, default=0.75)
    ap.add_argument("--dtype", default="fp32", choices=sorted(BYTES))
    ap.add_argument("--torchvision", help="torchvision model name, e.g. resnet18")
    ap.add_argument("--budget-frac", type=float, default=0.2)
    ap.add_argument("--adapter-rank", type=int, default=4)
    a = ap.parse_args(argv)
    if a.shape:
        m, n = map(int, a.shape.lower().split("x"))
        out = split_for_matrix(m, n, a.budget_mib * 2 ** 20, a.base_fraction, a.dtype)
    elif a.torchvision:
        out = _torchvision_plan(a.torchvision, a.budget_frac, a.adapter_rank, a.dtype)
    else:
        ap.error("give --shape or --torchvision")
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
