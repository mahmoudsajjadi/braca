"""Exact allocation under the additive rank-gain surrogate."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .qbraca import base_unit_bytes, dense_bytes


class FrontierLimitExceeded(RuntimeError):
    """The exact search reached the declared resource limit."""


@dataclass(frozen=True)
class Frontier:
    costs: np.ndarray
    values: np.ndarray

    def at(self, budget):
        j = int(np.searchsorted(self.costs, budget, side="right")) - 1
        return float(self.values[j]) if j >= 0 else -math.inf


def pareto(costs, values):
    order = np.lexsort((-values, costs))
    costs, values = costs[order], values[order]
    first = np.r_[True, costs[1:] != costs[:-1]]
    costs, values = costs[first], values[first]
    improves = np.r_[True, values[1:] > np.maximum.accumulate(values)[:-1]]
    return Frontier(costs[improves], values[improves])


def factored_options(layer, bits):
    """The two independent option groups used by the quantized greedy rule."""
    base_prefix = np.r_[0., np.cumsum(layer.base_gains)]
    ranks = np.arange(layer.min_base_rank, layer.k_cap + 1, dtype=np.int64)
    base_cost = base_unit_bytes(layer.m, layer.n, bits)*ranks
    base_value = base_prefix[ranks]
    if layer.k_cap < len(layer.base_gains):
        base_cost = np.r_[base_cost, dense_bytes(layer.m, layer.n, bits)]
        base_value = np.r_[base_value, base_prefix[-1]]
    adapter_value = np.r_[0., np.cumsum(layer.adapter_gains)]
    adapter_cost = 4*(layer.m+layer.n)*np.arange(len(adapter_value),dtype=np.int64)
    return pareto(base_cost,base_value), pareto(adapter_cost,adapter_value)


def add_group(frontier, options, cap, limit):
    """Merge reachable costs, maintaining a Pareto frontier after each batch."""
    merged = None
    batch_size = max(1, 250_000//len(frontier.costs))
    for start in range(0,len(options.costs),batch_size):
        stop = start + batch_size
        costs = (options.costs[start:stop,None] + frontier.costs).ravel()
        values = (options.values[start:stop,None] + frontier.values).ravel()
        legal = costs <= cap
        if not legal.any():
            continue
        costs, values = costs[legal], values[legal]
        if merged is not None:
            costs = np.r_[merged.costs,costs]
            values = np.r_[merged.values,values]
        merged = pareto(costs, values)
    if merged is None:
        raise ValueError("cap is smaller than the minimum base storage")
    if len(merged.costs) > limit:
        raise FrontierLimitExceeded(f"exact frontier has {len(merged.costs)} states, limit {limit}")
    return merged


def exact_frontier(layers, cap, bits, *, include_adapters=True, limit=100_000):
    frontier = Frontier(np.array([0],dtype=np.int64),np.array([0.]))
    for layer in layers:
        base, adapter = factored_options(layer,bits)
        frontier = add_group(frontier,base,cap,limit)
        if include_adapters:
            frontier = add_group(frontier,adapter,cap,limit)
    return frontier


def zero_adapter_certificate(base, budget, adapter_density, minimum_adapter_bytes):
    """Check the displaced base value at all available integer byte counts.

    The certificate is sufficient for the supplied surrogate. Density is an
    upper bound on gain per byte for each nonzero adapter prefix.
    """
    if minimum_adapter_bytes <= 0 or adapter_density < 0:
        raise ValueError("require positive adapter cost and nonnegative gain density")
    feasible_budget = budget - minimum_adapter_bytes
    if feasible_budget < base.costs[0]:
        return True
    retained = np.unique(np.r_[base.costs[base.costs <= feasible_budget], feasible_budget])
    # Within each plateau, the largest displacement is at its first byte.
    return all(base.at(budget) - base.at(int(t)) >= adapter_density*(budget-t)
               for t in retained)


def precision_step(tail_gain, extra_rounding, adapter_gain=0):
    """Net decrease in the equal-cap additive squared-error objective."""
    return tail_gain + adapter_gain - extra_rounding
