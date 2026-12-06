"""``braca-calc``: layerwise storage plan of a PyTorch model under a byte budget.

Given a model and a total storage budget, prints for every compressible layer the frozen base rank ``k_l`` (or a dense
base), the trainable adapter rank ``r_l`` and the exact bytes of each part, plus the fixed storage of everything else
and the total against the dense fp32 model. Byte accounting is that of the paper:

* fp32 base (``--bits 32``): ``(m + n) * 4`` bytes per rank unit, dense ``m * n * 4``;
* q-bit base (``--bits 2..8``): ``ceil(q (m + n) / 8) + 8`` bytes per rank unit (one fp32 scale per factor vector),
  dense ``ceil(q m n / 8) + 4 m`` (one fp32 scale per output row);
* adapters are fp32, ``(m + n) * 4`` bytes per rank unit;
* everything that is not compressed (other layers, biases, normalization parameters and buffers) is fixed fp32 storage.

Two planning modes:

* **with gains** (``--gains gains.json``): the BRaCA rule, one greedy list of base and adapter units priced in bytes.
  The file maps layer names to ``{"base": [...], "adapter": [...]}`` nonincreasing gains, e.g. computed from two pilot
  fits on disjoint halves of the adaptation data (``braca.allocation.adapter_gains_from_probes`` or
  ``braca.recovery.sure_adapter_gains``; see ``experiments/cifar_adapt_v13.py`` for the activation-weighted version).
* **data free** (default): no adaptation data are available to estimate adapter gains, so every layer gets a fixed
  fp32 adapter of rank ``--adapter-rank`` and the rest of the budget is filled with base units by the same greedy rule
  using each layer's relative singular-value energy ``sigma_i(W)^2 / ||W||_F^2``. This is a storage plan, not the
  split BRaCA would choose from data.

Examples::

    braca-calc --model resnet18 --budget-mib 3.5 --bits 4
    braca-calc --model resnet18-cifar --budget-frac 0.10 --bits 4 --json
    braca-calc --model vit-tiny-cifar --budget-frac 0.05 --bits 32 --adapter-rank 2
    braca-calc --model mypkg.nets:MyNet --weights my.pt --budget-mib 8 --gains gains.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import sys

import numpy as np

from . import allocation, qbraca
from .matrix_plan import plan_matrix

FP32 = 4
MIB = 2 ** 20


def load_model(spec: str, weights: str | None = None, num_classes: int | None = None):
    """``resnet18-cifar``, ``vit-tiny-cifar``, any torchvision model name, or ``package.module:attribute``."""
    import torch

    from . import models

    kw = {} if num_classes is None else {"num_classes": num_classes}
    if spec == "resnet18-cifar":
        model = models.resnet18_cifar(**kw)
    elif spec == "vit-tiny-cifar":
        model = models.ViTTiny(**kw)
    elif ":" in spec:
        mod, attr = spec.split(":", 1)
        obj = getattr(importlib.import_module(mod), attr)
        model = obj(**kw) if callable(obj) and not isinstance(obj, torch.nn.Module) else obj
    else:
        import torchvision

        if not hasattr(torchvision.models, spec):
            raise SystemExit(f"unknown model {spec!r}: use resnet18-cifar, vit-tiny-cifar, a torchvision name or module:attr")
        model = getattr(torchvision.models, spec)(weights=None, **kw)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.eval()


def compressible_layers(model, compress_ends: bool = False, exclude: str | None = None):
    """(name, module, m, n) for every nn.Linear and ungrouped nn.Conv2d, in module order. By default the first and the
    last such layer (stem and classifier) stay fixed, as in the paper."""
    import torch.nn as nn

    layers = [(n, mod) for n, mod in model.named_modules()
              if isinstance(mod, nn.Linear) or (isinstance(mod, nn.Conv2d) and mod.groups == 1)]
    if not compress_ends and len(layers) > 2:
        layers = layers[1:-1]
    if exclude:
        layers = [(n, mod) for n, mod in layers if not re.search(exclude, n)]
    return [(n, mod, mod.weight.shape[0], mod.weight[0].numel()) for n, mod in layers]


def fixed_bytes(model, layers) -> int:
    """fp32 bytes of every floating parameter and buffer except the weights of the compressible layers."""
    skip = {id(mod.weight) for _, mod, _, _ in layers}
    seen, tot = set(), 0
    for t in list(model.parameters()) + list(model.buffers()):
        if id(t) in skip or id(t) in seen or not t.is_floating_point():
            continue
        seen.add(id(t))
        tot += t.numel() * FP32
    return tot


def weight_energy_gains(mod) -> np.ndarray:
    W = mod.weight.detach().float().reshape(mod.weight.shape[0], -1).cpu().numpy().astype(float)
    sv = np.linalg.svd(W, compute_uv=False)
    return sv ** 2 / max(float(np.sum(sv ** 2)), 1e-300)


def _layer_cost(m, n, k, r, dense, bits):
    base = (m * n * FP32 if dense else (m + n) * k * FP32) if bits == 32 else qbraca.base_bytes_q(m, n, k, dense, bits)
    return base, (m + n) * r * FP32


def plan_model(model, budget_bytes: int, bits: int = 4, adapter_rank: int = 4, gains: dict | None = None,
               compress_ends: bool = False, exclude: str | None = None) -> dict:
    """Layerwise plan of ``model`` within ``budget_bytes`` total stored bytes. Returns a dict with per-layer rows and
    totals; ``rows[i]`` has name, shape, k, r, dense, base_bytes, adapter_bytes."""
    if bits != 32 and not 2 <= bits <= 8:
        raise ValueError("bits must be 32 (fp32 base) or between 2 and 8")
    layers = compressible_layers(model, compress_ends, exclude)
    if not layers:
        raise ValueError("no compressible nn.Linear / nn.Conv2d layers")
    fixed = fixed_bytes(model, layers)
    alloc = budget_bytes - fixed
    if alloc <= 0:
        raise ValueError(f"budget {budget_bytes} B does not cover the fixed storage {fixed} B")
    specs = []
    for name, mod, m, n in layers:
        if gains is not None:
            if name not in gains:
                raise ValueError(f"gains file has no entry for layer {name!r}")
            g = gains[name]
            specs.append(allocation.LayerSpec(name, m, n, np.asarray(g["base"], float), np.asarray(g.get("adapter", []), float),
                                              min_base_rank=1))
        else:
            specs.append(allocation.LayerSpec(name, m, n, weight_energy_gains(mod), np.zeros(0), min_base_rank=1))
    try:
        if gains is not None:
            plan = (allocation.greedy_allocate(specs, alloc).ranks if bits == 32 else qbraca.greedy_allocate_quant(specs, alloc, bits)[0])
            mode = "BRaCA greedy split from the supplied gains"
        else:
            plan = (allocation.sequential_allocation(specs, alloc, adapter_rank).ranks if bits == 32
                    else qbraca.sequential_allocation_quant(specs, alloc, adapter_rank, bits)[0])
            mode = f"data free: fixed fp32 adapters of rank {adapter_rank}, base by relative singular-value energy"
    except ValueError as e:
        raise ValueError(f"budget too small for this model and setting: {e}") from None
    rows = []
    for name, mod, m, n in layers:
        k, r, dense = plan[name]
        b, a = _layer_cost(m, n, k, r, dense, bits)
        rows.append(dict(name=name, shape=[m, n], k=int(k), r=int(r), dense=bool(dense), base_bytes=int(b), adapter_bytes=int(a)))
    comp = sum(x["base_bytes"] + x["adapter_bytes"] for x in rows)
    dense_comp = sum(m * n for _, _, m, n in layers) * FP32
    total = fixed + comp
    assert total <= budget_bytes
    return dict(mode=mode, bits=bits, budget_bytes=int(budget_bytes), fixed_bytes=int(fixed), compressible_bytes=int(comp),
                total_bytes=int(total), dense_fp32_bytes=int(dense_comp + fixed), dense_compressible_fp32_bytes=int(dense_comp),
                share_of_dense=total / (dense_comp + fixed), layers=rows)


def format_plan(p: dict) -> str:
    w = max(len(x["name"]) for x in p["layers"])
    base_lab = "fp32" if p["bits"] == 32 else f"{p['bits']}-bit"
    out = [f"Plan: {p['mode']}; base {base_lab}, adapters fp32", "",
           f"{'layer':<{w}}  {'m x n':>11}  {'k':>5}  {'r':>3}  {'base B':>10}  {'adapter B':>10}"]
    for x in p["layers"]:
        k = "dense" if x["dense"] else str(x["k"])
        out.append(f"{x['name']:<{w}}  {x['shape'][0]:>5}x{x['shape'][1]:<5}  {k:>5}  {x['r']:>3}  {x['base_bytes']:>10,}  {x['adapter_bytes']:>10,}")
    out += ["",
            f"compressible layers   {p['compressible_bytes']:>13,} B   (dense fp32 {p['dense_compressible_fp32_bytes']:,} B)",
            f"fixed storage         {p['fixed_bytes']:>13,} B",
            f"total                 {p['total_bytes']:>13,} B = {p['total_bytes'] / MIB:.3f} MiB of budget {p['budget_bytes'] / MIB:.3f} MiB",
            f"dense fp32 model      {p['dense_fp32_bytes']:>13,} B = {p['dense_fp32_bytes'] / MIB:.3f} MiB"
            f"  ->  plan is {100 * p['share_of_dense']:.1f}% of dense ({p['dense_fp32_bytes'] / p['total_bytes']:.1f}x smaller)"]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="braca-calc", description="Layerwise base/adapter storage plan under a byte budget.")
    modes = ap.add_mutually_exclusive_group(required=True)
    modes.add_argument("--matrix-plan", help="JSON matrix spectrum, gains and rounding diagnostics")
    modes.add_argument("--model", help="resnet18-cifar, vit-tiny-cifar, a torchvision name, or module:attr")
    ap.add_argument("--weights", help="state_dict file (.pt) to load into the model")
    ap.add_argument("--num-classes", type=int)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--budget-mib", type=float, help="total storage budget in MiB (fixed storage included)")
    g.add_argument("--budget-frac", type=float, help="budget as a share of the dense fp32 compressible weights, "
                                                     "plus the fixed storage (the paper's cap)")
    ap.add_argument("--bits", type=int, default=4, help="base precision: 32 (fp32) or 2..8 (default 4)")
    ap.add_argument("--adapter-rank", type=int, default=4, help="data-free mode: fp32 adapter rank per layer (default 4)")
    ap.add_argument("--gains", help="JSON {layer: {base: [...], adapter: [...]}} -> BRaCA greedy split")
    ap.add_argument("--compress-ends", action="store_true", help="also compress the first and last layer")
    ap.add_argument("--exclude", help="regular expression of layer names to keep fixed")
    ap.add_argument("--json", action="store_true", help="print the plan as JSON")
    a = ap.parse_args(argv)
    if a.matrix_plan:
        if a.budget_mib is not None or a.budget_frac is not None:
            ap.error("--matrix-plan takes its budget from the JSON input")
        try:
            with open(a.matrix_plan, encoding="utf-8") as f:
                result = plan_matrix(json.load(f))
        except (OSError, TypeError, ValueError) as exc:
            ap.error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    if a.budget_mib is None and a.budget_frac is None:
        ap.error("--model requires --budget-mib or --budget-frac")
    model = load_model(a.model, a.weights, a.num_classes)
    if a.budget_mib is not None:
        budget = int(a.budget_mib * MIB)
    else:
        layers = compressible_layers(model, a.compress_ends, a.exclude)
        budget = int(a.budget_frac * sum(m * n for _, _, m, n in layers) * FP32) + fixed_bytes(model, layers)
    gains = None
    if a.gains:
        with open(a.gains, encoding="utf-8") as f:
            gains = json.load(f)
    try:
        p = plan_model(model, budget, a.bits, a.adapter_rank, gains, a.compress_ends, a.exclude)
    except ValueError as e:
        print(f"braca-calc: {e}", file=sys.stderr)
        return 2
    print(json.dumps(p, indent=1) if a.json else format_plan(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
