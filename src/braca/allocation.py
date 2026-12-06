"""Budget allocation between frozen base rank and trainable adapter rank, across layers.

Every rank unit of layer l costs (m_l + n_l) stored values. Base units have
gains g^B_{l,i} (energy recovered by keeping base component i) and adapter units
have gains g^A_{l,j} (estimated task energy of adapter component j, net of an
estimation penalty). Both lists are nonincreasing, so a greedy rule that buys the
best gain per byte selects prefixes of each list. For a single matrix with equal
costs and no penalty this reduces to taking the K largest values of the merged
base/task spectrum, which is optimal in the orthogonal-subspace model of
Proposition A; elsewhere the rule is a heuristic and is evaluated empirically.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from .memory import BYTES


@dataclass
class LayerSpec:
    name: str
    m: int
    n: int
    base_gains: np.ndarray  # nonincreasing, length <= min(m, n)
    adapter_gains: np.ndarray = field(default_factory=lambda: np.zeros(0))  # nonincreasing, >= 0
    min_base_rank: int = 0

    @property
    def unit_values(self) -> int:
        return self.m + self.n

    @property
    def k_cap(self) -> int:
        """Largest base rank whose factors are not larger than the dense matrix."""
        return min(len(self.base_gains), (self.m * self.n) // (self.m + self.n))


@dataclass
class Allocation:
    ranks: dict  # name -> (k, r, dense_base: bool)
    used_bytes: int
    budget_bytes: int
    trace: list = field(default_factory=list)

    def k(self, name):
        return self.ranks[name][0]

    def r(self, name):
        return self.ranks[name][1]


def layer_bytes(spec: LayerSpec, k: int, r: int, dense: bool, dtype: str = "fp32") -> int:
    b = BYTES[dtype]
    base = spec.m * spec.n * b if dense else spec.unit_values * k * b
    return base + spec.unit_values * r * b


def greedy_allocate(layers: list[LayerSpec], budget_bytes: int, dtype: str = "fp32", allow_dense: bool = True) -> Allocation:
    """Greedy marginal gain per byte. Ties broken toward the base (no estimation risk)."""
    b = BYTES[dtype]
    state = {L.name: [L.min_base_rank, 0, False] for L in layers}
    used = sum(layer_bytes(L, L.min_base_rank, 0, False, dtype) for L in layers)
    if used > budget_bytes:
        raise ValueError("budget smaller than the minimum base ranks")
    heap = []

    def push(L):
        k, r, dense = state[L.name]
        cost = L.unit_values * b
        if not dense and k < L.k_cap:
            heapq.heappush(heap, (-(L.base_gains[k] / cost), 0, L.name, "base"))
        elif not dense and allow_dense and k < len(L.base_gains):
            extra = L.m * L.n * b - L.unit_values * k * b
            heapq.heappush(heap, (-(float(np.sum(L.base_gains[k:])) / max(extra, 1)), 0, L.name, "dense"))
        if r < len(L.adapter_gains) and L.adapter_gains[r] > 0:
            heapq.heappush(heap, (-(L.adapter_gains[r] / cost), 1, L.name, "adapter"))

    by_name = {L.name: L for L in layers}
    for L in layers:
        push(L)
    trace = []
    while heap:
        neg, _, name, kind = heapq.heappop(heap)
        L = by_name[name]
        k, r, dense = state[name]
        # stale entries: recompute validity
        if kind == "base" and (dense or k >= L.k_cap):
            continue
        if kind == "adapter" and (r >= len(L.adapter_gains)):
            continue
        if kind == "dense" and dense:
            continue
        if kind == "base":
            cost = L.unit_values * b
        elif kind == "adapter":
            cost = L.unit_values * b
        else:
            cost = L.m * L.n * b - L.unit_values * k * b
        # drop the matching (possibly duplicated) entry and skip if it does not fit
        if used + cost > budget_bytes:
            continue
        if kind == "base":
            state[name][0] += 1
        elif kind == "adapter":
            state[name][1] += 1
        else:
            state[name][2] = True
        used += cost
        trace.append((name, kind, -neg, used))
        # remove other stale entries for this layer lazily: push fresh candidates
        heap = [h for h in heap if h[2] != name]
        heapq.heapify(heap)
        push(L)
    ranks = {n: (s[0], s[1], s[2]) for n, s in state.items()}
    return Allocation(ranks, used, budget_bytes, trace)


def merged_spectrum_split(base_sv: np.ndarray, task_gain: np.ndarray, K: int) -> tuple[int, int]:
    """Single matrix, equal unit costs: take the K largest of {sigma_i(W0)^2} U {task gains}
    (both lists as prefixes). Returns (k, r). Ties go to the base."""
    bg = np.asarray(base_sv, float) ** 2
    tg = np.asarray(task_gain, float)
    k = r = 0
    for _ in range(K):
        nb = bg[k] if k < len(bg) else -np.inf
        na = tg[r] if r < len(tg) else -np.inf
        if na > nb and na > 0:
            r += 1
        elif nb > -np.inf:
            k += 1
        else:
            break
    return k, r


def adapter_gains_from_probes(D1: np.ndarray, D2: np.ndarray, weight: float = 1.0, penalty_scale: float = 1.0) -> dict:
    """Split-half estimate of the task-update spectrum and its noise floor.

    D1, D2: pilot updates estimated from disjoint halves of the adaptation data.
    signal = (D1 + D2)/2 approximates the full-data update; noise = (D1 - D2)/2 has the
    same distribution as the noise of the mean when the halves are exchangeable. Gains are
    weight * (sigma_j(signal)^2 - penalty_scale * ||noise||_op^2)_+ ; the penalty mirrors the
    per-rank estimation term of Theorem A, which scales with ||A^*(eps)||_op^2."""
    from .compression import svd

    sig = svd((D1 + D2) / 2, compute_uv=False)
    tau = np.linalg.norm((D1 - D2) / 2, 2) ** 2
    gains = weight * np.clip(sig ** 2 - penalty_scale * tau, 0, None)
    return {"gains": gains, "signal_sv": sig, "noise_op_sq": float(tau)}


def uniform_allocation(layers: list[LayerSpec], budget_bytes: int, adapter_fraction: float, dtype: str = "fp32") -> Allocation:
    """Uniform shared rank: every layer gets the same total rank K (largest that fits the
    budget), split as r = round(adapter_fraction * K), k = K - r. A base rank above the
    layer's k_cap is stored densely instead (cheaper)."""
    b = BYTES[dtype]

    def plan(K):
        ranks, used = {}, 0
        for L in layers:
            r = min(int(round(adapter_fraction * K)), min(L.m, L.n))
            k = K - int(round(adapter_fraction * K))
            dense = k > L.k_cap
            ranks[L.name] = (0 if dense else k, r, dense)
            used += layer_bytes(L, 0 if dense else k, r, dense, dtype)
        return ranks, used

    best = plan(0)
    K = 1
    while True:
        cand = plan(K)
        if cand[1] > budget_bytes or K > max(min(L.m, L.n) for L in layers) * 2:
            break
        best = cand
        K += 1
    return Allocation(best[0], best[1], budget_bytes)


def base_only_greedy(layers: list[LayerSpec], budget_bytes: int, dtype: str = "fp32") -> Allocation:
    stripped = [LayerSpec(L.name, L.m, L.n, L.base_gains, np.zeros(0), L.min_base_rank) for L in layers]
    return greedy_allocate(stripped, budget_bytes, dtype)


def sequential_allocation(layers: list[LayerSpec], budget_bytes: int, adapter_rank: int, dtype: str = "fp32") -> Allocation:
    """Compress-then-adapt: reserve a fixed LoRA rank in every layer, then fill the remaining
    budget with base rank by the greedy base-only rule."""
    b = BYTES[dtype]
    reserve = sum(L.unit_values * adapter_rank * b for L in layers)
    if reserve > budget_bytes:
        raise ValueError("adapter reservation exceeds budget")
    base = base_only_greedy(layers, budget_bytes - reserve, dtype)
    ranks = {n: (k, adapter_rank, d) for n, (k, _, d) in base.ranks.items()}
    return Allocation(ranks, base.used_bytes + reserve, budget_bytes)
