"""BRaCA with a quantized frozen base (protocol amendment 1.9).

Byte accounting per layer (m x n reshaped convolution):
  low-rank base unit   ceil((m + n) * q / 8) + 8 bytes: int-q entries of one column of U and one row of V, plus one
                       fp32 scale for each (symmetric round-to-nearest, one scale per rank component per factor)
  dense base           ceil(m * n * q / 8) + 4 m bytes (one fp32 scale per output row, as the quantized baseline)
  adapter unit         (m + n) * 4 bytes (fp32 LoRA, as every method)
The greedy rule is that of ``allocation.greedy_allocate`` (best gain per byte, ties toward the base, minimum base
rank per layer, dense switch once the factors would exceed the dense matrix) with these unit costs.
"""
from __future__ import annotations

import heapq

import numpy as np

FP32 = 4


def base_unit_bytes(m: int, n: int, q: int) -> int:
    return -(-(m + n) * q // 8) + 8


def dense_bytes(m: int, n: int, q: int) -> int:
    return -(-(m * n * q) // 8) + 4 * m


def layer_bytes(m: int, n: int, k: int, r: int, dense: bool, q: int) -> int:
    return (dense_bytes(m, n, q) if dense else base_unit_bytes(m, n, q) * k) + (m + n) * r * FP32


def greedy_allocate_quant(layers, budget: int, q: int):
    """Returns ({name: (k, r, dense)}, used bytes). ``layers`` are ``allocation.LayerSpec``."""
    state = {L.name: [L.min_base_rank, 0, False] for L in layers}
    used = sum(base_unit_bytes(L.m, L.n, q) * L.min_base_rank for L in layers)
    if used > budget:
        raise ValueError("budget smaller than the minimum base ranks")
    heap = []

    def push(L):
        k, r, dense = state[L.name]
        cb, ca = base_unit_bytes(L.m, L.n, q), (L.m + L.n) * FP32
        if not dense and k < L.k_cap:
            heapq.heappush(heap, (-(L.base_gains[k] / cb), 0, L.name, "base"))
        elif not dense and k < len(L.base_gains):
            extra = dense_bytes(L.m, L.n, q) - cb * k
            heapq.heappush(heap, (-(float(np.sum(L.base_gains[k:])) / max(extra, 1)), 0, L.name, "dense"))
        if r < len(L.adapter_gains) and L.adapter_gains[r] > 0:
            heapq.heappush(heap, (-(L.adapter_gains[r] / ca), 1, L.name, "adapter"))

    by = {L.name: L for L in layers}
    for L in layers:
        push(L)
    while heap:
        _, _, name, kind = heapq.heappop(heap)
        L = by[name]
        k, r, dense = state[name]
        if kind == "base" and (dense or k >= L.k_cap):
            continue
        if kind == "adapter" and r >= len(L.adapter_gains):
            continue
        if kind == "dense" and dense:
            continue
        cb = base_unit_bytes(L.m, L.n, q)
        cost = {"base": cb, "adapter": (L.m + L.n) * FP32, "dense": dense_bytes(L.m, L.n, q) - cb * k}[kind]
        if used + cost > budget:
            continue
        if kind == "base":
            state[name][0] += 1
        elif kind == "adapter":
            state[name][1] += 1
        else:
            state[name][0], state[name][2] = 0, True
        used += cost
        heap = [h for h in heap if h[2] != name]
        heapq.heapify(heap)
        push(L)
    return {n: tuple(s) for n, s in state.items()}, used


def quantize_factors_(mod, q: int, dense: bool):
    """Fake-quantize the frozen base of a ``BudgetedConv2d`` in place: U per column, V per row, dense per row."""
    from .adapters import quantize_rows

    if dense:
        mod.Wd.copy_(quantize_rows(mod.Wd.view(mod.m, -1), q).view_as(mod.Wd))
    elif mod.k > 0:
        U = mod.U.view(mod.m, mod.k)
        mod.U.copy_(quantize_rows(U.T.contiguous(), q).T.contiguous().view_as(mod.U))
        mod.V.copy_(quantize_rows(mod.V.view(mod.k, -1), q).view_as(mod.V))


# ---------------------------------------------------------------------------------------------------------------
# Quantized baselines (protocol amendment 1.12): the validation-selected split and magnitude pruning with LoRA, with
# their frozen bases stored at q bits under the same byte accounting as BRaCA's quantized base.

def dense_cap_q(m: int, n: int, q: int) -> int:
    """Largest low-rank base rank whose q-bit factors are not larger than a dense q-bit base."""
    return dense_bytes(m, n, q) // base_unit_bytes(m, n, q)


def uniform_allocation_quant(layers, budget: int, adapter_fraction: float, q: int):
    """``allocation.uniform_allocation`` with q-bit base units: every layer gets the same total rank K (largest that
    fits), r = round(adapter_fraction * K) fp32 adapter units and k = K - r base units; a base rank above
    ``dense_cap_q`` is stored as a dense q-bit base instead. Returns ({name: (k, r, dense)}, used bytes)."""

    def plan(K):
        ranks, used = {}, 0
        for L in layers:
            ra = int(round(adapter_fraction * K))
            r = min(ra, min(L.m, L.n))
            k = K - ra
            dense = k > dense_cap_q(L.m, L.n, q)
            ranks[L.name] = (0 if dense else k, r, dense)
            used += layer_bytes(L.m, L.n, 0 if dense else k, r, dense, q)
        return ranks, used

    best = plan(0)
    K = 1
    while True:
        cand = plan(K)
        if cand[1] > budget or K > max(min(L.m, L.n) for L in layers) * 2:
            break
        best = cand
        K += 1
    return best


def sequential_allocation_quant(layers, budget: int, adapter_rank: int, q: int):
    """``allocation.sequential_allocation`` with a q-bit base: reserve fp32 rank-``adapter_rank`` adapters in every
    layer, fill the rest with q-bit base units by the base-only greedy rule. Returns (plan, used bytes)."""
    from .allocation import LayerSpec

    reserve = sum((L.m + L.n) * adapter_rank * FP32 for L in layers)
    if reserve > budget:
        raise ValueError("adapter reservation exceeds budget")
    stripped = [LayerSpec(L.name, L.m, L.n, L.base_gains, np.zeros(0), L.min_base_rank) for L in layers]
    base, used = greedy_allocate_quant(stripped, budget - reserve, q)
    return {n: (k, adapter_rank, d) for n, (k, _, d) in base.items()}, used + reserve


def base_bytes_q(m: int, n: int, k: int, dense: bool, q: int) -> int:
    return dense_bytes(m, n, q) if dense else base_unit_bytes(m, n, q) * k


def sparse_bytes_q(m: int, n: int, nnz: int, q: int) -> int:
    """Magnitude-pruned base with q-bit values: packed values + indices (cheapest of CSR, COO and bitmap with the
    narrowest index type, as the fp32 baseline) + one fp32 scale per output row."""
    from .memory import sparse_bytes

    if nnz == 0:  # an empty base stores nothing (no values, indices or scales)
        return 0
    idx = min(c.index_bytes + c.metadata_bytes for c in (sparse_bytes(m, n, nnz, "fp32", f) for f in ("csr", "coo", "bitmap")))
    return -(-nnz * q // 8) + idx + 4 * m


def max_nnz_q(m: int, n: int, budget: int, q: int) -> int:
    """Largest number of kept entries whose q-bit sparse storage fits in ``budget`` bytes."""
    lo, hi = 0, m * n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sparse_bytes_q(m, n, mid, q) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def quantize_sparse_(mod, q: int):
    """Fake-quantize the kept entries of a sparse ``BudgetedConv2d`` base in place (one scale per output row; pruned
    entries stay exactly zero)."""
    from .adapters import quantize_rows

    mod.Ws.copy_(quantize_rows(mod.Ws.view(mod.m, -1), q).view_as(mod.Ws))
