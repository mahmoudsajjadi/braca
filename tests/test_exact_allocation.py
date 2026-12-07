from itertools import product

import numpy as np
import pytest

from braca.allocation import LayerSpec
from braca.exact_allocation import exact_frontier, factored_options, zero_adapter_certificate, precision_step
from braca.qbraca import greedy_allocate_quant


def test_frontier_matches_exhaustive_search_and_zero_adapter():
    layers = [LayerSpec("a", 5, 7, np.array([8.,5,2]), np.array([.15,.05]),1),
              LayerSpec("b", 6, 4, np.array([7.,4,1]), np.array([.2,.10]),1)]
    cap=100
    options=[group for layer in layers for group in factored_options(layer,4)]
    states=[(sum(option.costs[j] for option,j in zip(options,idx)),
             sum(option.values[j] for option,j in zip(options,idx)))
            for idx in product(*(range(len(group.costs)) for group in options))]
    joint=exact_frontier(layers,cap,4)
    for budget in range(32,cap+1):
        assert joint.at(budget)==pytest.approx(max((v for c,v in states if c<=budget),default=-np.inf))
    base=exact_frontier(layers,cap,4,include_adapters=False)
    density=max(float(np.max(layer.adapter_gains))/(4*(layer.m+layer.n)) for layer in layers)
    min_cost=min(4*(layer.m+layer.n) for layer in layers)
    assert zero_adapter_certificate(base, cap, density, min_cost)
    assert base.at(cap)==pytest.approx(joint.at(cap))
    assert not zero_adapter_certificate(base,cap,1,min_cost)


def test_unequal_byte_greedy_can_lose():
    layers=[LayerSpec("first",1,2,np.array([]),np.array([9.])),
            LayerSpec("second",2,3,np.array([]),np.array([12.]))]
    plan,_=greedy_allocate_quant(layers,20,4)
    assert plan["first"][1]==1 and plan["second"][1]==0
    assert exact_frontier(layers,20,4).at(20)==12


def test_precision_step_compares_two_equal_budget_objectives():
    reference=10+1-2
    candidate=3+9-4
    assert precision_step(10-3,9-1,4-2)==reference-candidate
