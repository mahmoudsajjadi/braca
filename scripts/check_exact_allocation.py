"""Compare greedy gains per byte with an exact frontier on small synthetic layer sets."""
from __future__ import annotations

from itertools import product
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from braca import qbraca
from braca.allocation import LayerSpec


def score(layer, k, r, dense):
    base = layer.base_gains if dense else layer.base_gains[:k]
    return float(base.sum() + layer.adapter_gains[:r].sum())


def choices(layer, bits):
    bases = [(k, False) for k in range(layer.min_base_rank, layer.k_cap + 1)]
    if layer.k_cap < len(layer.base_gains):
        bases.append((0, True))
    return [
        (qbraca.layer_bytes(layer.m, layer.n, k, r, dense, bits), score(layer, k, r, dense))
        for (k, dense), r in product(bases, range(len(layer.adapter_gains) + 1))
    ]


def exact_frontier(layers, cap, bits):
    """Keep the highest gain at each accumulated cost, then prune dominated states."""
    frontier = {0: 0.}
    for layer in layers:
        next_frontier = {}
        for (cost, gain), (extra, value) in product(frontier.items(), choices(layer, bits)):
            candidate = cost + extra
            if candidate <= cap:
                next_frontier[candidate] = max(next_frontier.get(candidate, -np.inf), gain + value)
        frontier, best = {}, -np.inf
        for cost, gain in sorted(next_frontier.items()):
            if gain > best:
                frontier[cost] = gain
                best = gain
    return max(frontier.values())


def greedy_score(layers, cap, bits):
    plan, used = qbraca.greedy_allocate_quant(layers, cap, bits)
    assert used == sum(qbraca.layer_bytes(layer.m, layer.n, *plan[layer.name], bits) for layer in layers)
    assert used <= cap
    return sum(score(layer, *plan[layer.name]) for layer in layers)


def main():
    layers = [LayerSpec("first", 1, 2, np.array([]), np.array([9.])),
              LayerSpec("second", 2, 3, np.array([]), np.array([12.]))]
    assert greedy_score(layers, 20, 4) == 9 and exact_frontier(layers, 20, 4) == 12
    rng = np.random.default_rng(20261204)
    results = []
    for run in range(100):
        layers = []
        for j in range(3):
            m, n = (int(value) for value in rng.integers(4, 11, size=2))
            base = np.sort(rng.lognormal(0, .7, size=min(m, n)))[::-1]
            adapt = np.sort(rng.lognormal(0, .7, size=3))[::-1]
            layers.append(LayerSpec(str(j), m, n, base, adapt, min_base_rank=1))
        for bits in (2, 4, 8):
            lo = sum(qbraca.base_unit_bytes(l.m, l.n, bits) for l in layers)
            hi = sum(qbraca.dense_bytes(l.m, l.n, bits) + (l.m + l.n) * 4 for l in layers)
            cap = int(rng.integers(lo, hi + 1))
            exact = exact_frontier(layers, cap, bits)
            brute = max(sum(g for _, g in plan) for plan in product(*(choices(l, bits) for l in layers))
                        if sum(c for c, _ in plan) <= cap)
            np.testing.assert_allclose(exact, brute)
            greedy = greedy_score(layers, cap, bits)
            assert greedy <= exact + 1e-10
            results.append(dict(run=run, bits=bits, cap=cap, score_greedy=greedy,
                                score_exact=exact, relative_gap=(exact-greedy) / exact))
    gaps = np.array([r["relative_gap"] for r in results])
    out = ROOT / "results" / "tables" / "exact_allocation_audit.json"
    out.write_text(json.dumps(dict(seed=20261204, cases=results, strictly_suboptimal=int((gaps > 1e-10).sum()),
                                   median_relative_gap=float(np.median(gaps)), max_relative_gap=float(gaps.max())),
                              indent=2), encoding="utf-8")
    print(f"{len(gaps)} exact frontiers verified against enumeration; {(gaps > 1e-10).sum()} greedy gaps; "
          f"median {100*np.median(gaps):.2f}%, max {100*gaps.max():.2f}% surrogate value")


if __name__ == "__main__":
    main()
