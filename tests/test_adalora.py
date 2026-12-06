"""AdaLoRA baseline: forward identity, byte accounting, budget schedule and byte-budgeted pruning."""
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from braca.adalora import (AdaLoRAConv2d, ByteRankAllocator, adalora_modules, adapter_values,  # noqa: E402
                           budget_schedule, orth_penalty)
from braca.adapters import BudgetedConv2d  # noqa: E402

pytestmark = pytest.mark.torch


def _layer(cin=4, out=6, k=3, r0=5, base_rank=2, seed=0):
    torch.manual_seed(seed)
    conv = nn.Conv2d(cin, out, k, 1, 1, bias=False)
    base = BudgetedConv2d(conv, "lowrank", k=base_rank, r=0)
    return conv, base, AdaLoRAConv2d(base, conv, r0, seed=seed)


def test_starts_at_base_and_update_matches_forward():
    conv, base, m = _layer()
    x = torch.randn(2, 4, 7, 7)
    assert torch.allclose(m(x), base(x))  # lambda = 0 at initialisation
    with torch.no_grad():
        m.lam.copy_(torch.linspace(0.5, 1.5, m.r0))
    D = m.adapter_update().view_as(conv.weight)
    assert torch.allclose(m(x) - base(x), F.conv2d(x, D, None, 1, 1), atol=1e-5)


def test_triplet_cost_and_kept_count():
    conv, base, m = _layer(cin=4, out=6, k=3, r0=5)
    assert m.triplet_values == 6 + 4 * 9 + 1
    with torch.no_grad():
        m.lam.copy_(torch.tensor([1.0, 0.0, 2.0, 0.0, 0.0]))
    assert m.kept() == 2
    model = nn.Sequential(m)
    assert adapter_values(model) == 2 * (6 + 36 + 1)


def test_budget_schedule_endpoints_and_monotone():
    total, ti, tf, b0, b1 = 100, 10, 30, 1000.0, 400.0
    assert budget_schedule(5, total, ti, tf, b0, b1) == (b0, False)
    assert budget_schedule(total, total, ti, tf, b0, b1) == (b1, True)
    vals = [budget_schedule(s, total, ti, tf, b0, b1)[0] for s in range(ti + 1, total - tf + 1)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))
    assert all(b1 <= v <= b0 for v in vals)


def test_prune_respects_bytes_and_keeps_highest_scores():
    _, _, m1 = _layer(cin=4, out=6, r0=4, seed=1)   # triplet cost 43
    _, _, m2 = _layer(cin=8, out=16, r0=4, seed=2)  # triplet cost 89
    model = nn.Sequential(m1, m2)
    with torch.no_grad():
        for m in (m1, m2):
            m.lam.fill_(1.0)
    alloc = ByteRankAllocator(model, target_values=3 * 43 + 89, total_steps=10, t_init=1, t_final=3)
    k1, k2 = id(m1), id(m2)
    for m, s in ((m1, [4.0, 3.0, 2.0, 0.1]), (m2, [5.0, 0.2, 0.1, 0.05])):
        for name in ("lam", "P", "Q"):
            p = getattr(m, name)
            alloc.ipt[(id(m), name)] = torch.zeros_like(p)
            alloc.unc[(id(m), name)] = torch.zeros_like(p)
        alloc.ipt[(id(m), "lam")] = torch.tensor(s)
        alloc.unc[(id(m), "lam")] = torch.ones(4)
    assert (k1, k2) == (id(m1), id(m2))
    used = alloc.prune_to(alloc.target)
    assert used <= alloc.target and adapter_values(model) == used
    assert m2.lam[0] != 0 and m1.lam[:3].ne(0).all()   # scores 5, 4, 3, 2 kept
    assert m1.lam[3] == 0 and m2.lam[1:].eq(0).all()


def test_training_loop_ends_within_byte_budget():
    torch.manual_seed(0)
    convs = [nn.Conv2d(3, 8, 3, 1, 1, bias=False), nn.Conv2d(8, 8, 3, 1, 1, bias=False)]
    mods = [AdaLoRAConv2d(BudgetedConv2d(c, "lowrank", k=2, r=0), c, 4, seed=i) for i, c in enumerate(convs)]
    model = nn.Sequential(mods[0], nn.ReLU(), mods[1], nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 2))
    target = 4 * (8 + 27 + 1)  # fewer bytes than the 8 initial triplets
    total = 40
    alloc = ByteRankAllocator(model, target, total, t_init=4, t_final=12)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x, y = torch.randn(16, 3, 6, 6), torch.randint(0, 2, (16,))
    finals = []
    for step in range(1, total + 1):
        loss = F.cross_entropy(model(x), y) + 0.1 * orth_penalty(model)
        opt.zero_grad()
        loss.backward()
        opt.step()
        finals.append(alloc.step(step))
        if finals[-1]:
            assert adapter_values(model) <= target
    assert finals[-1] and not finals[0]
    assert sum(m.kept() for m in adalora_modules(model)) > 0
    assert not any(p.requires_grad for m in mods for p in m.base.parameters())


def test_target_above_initial_rejected():
    _, _, m = _layer(r0=2)
    with pytest.raises(ValueError):
        ByteRankAllocator(nn.Sequential(m), target_values=10 ** 6, total_steps=10, t_init=1, t_final=2)
