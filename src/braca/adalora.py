"""AdaLoRA (Zhang et al., ICLR 2023) for convolutions, with the rank budget expressed in bytes.

The adapter of a layer with weight W (out x n, n = cin*kh*kw) is Delta = P diag(lambda) Q with P (out x r0),
lambda (r0), Q (r0 x n); P and Q are initialised N(0, 0.02^2) and lambda at zero, as in the reference
implementation. Training adds the orthogonality penalty ||P^T P - I||_F^2 + ||Q Q^T - I||_F^2 (per layer).
Each triplet i is scored by the smoothed sensitivity-times-uncertainty importance of lambda_i plus the mean
importance of column i of P and row i of Q (beta1 = beta2 = 0.85). A cubic schedule lowers the budget from all
r0 triplets to the target after t_init steps and holds it for the last t_final steps; pruning sets lambda_i to
zero for the lowest-scoring triplets.

Change from the reference implementation, needed for a storage-matched comparison: the budget is a number of
bytes, not of triplets. A kept triplet of layer l costs (out_l + n_l + 1) values; triplets are kept in order of
decreasing score while they fit. Storage counts only kept triplets (pruned ones are dropped when saving).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaLoRAConv2d(nn.Module):
    """y = base(x) + conv1x1(conv(x, Q) * lambda, P). ``base`` is any frozen module with the conv's signature."""

    def __init__(self, base: nn.Module, conv: nn.Conv2d, r0: int, init_std: float = 0.02, seed: int = 0):
        super().__init__()
        out, cin, kh, kw = conv.weight.shape
        self.base, self.m, self.n, self.r0 = base, out, cin * kh * kw, r0
        self.stride, self.padding, self.dilation = conv.stride, conv.padding, conv.dilation
        g = torch.Generator().manual_seed(seed)
        self.Q = nn.Parameter(torch.randn(r0, cin, kh, kw, generator=g) * init_std)
        self.lam = nn.Parameter(torch.zeros(r0))
        self.P = nn.Parameter(torch.randn(out, r0, 1, 1, generator=g) * init_std)

    def forward(self, x):
        a = F.conv2d(x, self.Q, None, self.stride, self.padding, self.dilation)
        return self.base(x) + F.conv2d(a * self.lam.view(1, -1, 1, 1), self.P)

    def orth_penalty(self):
        P = self.P.view(self.m, self.r0)
        Q = self.Q.view(self.r0, -1)
        eye = torch.eye(self.r0, device=P.device, dtype=P.dtype)
        return ((P.T @ P - eye) ** 2).sum() + ((Q @ Q.T - eye) ** 2).sum()

    @property
    def triplet_values(self) -> int:
        return self.m + self.n + 1

    def kept(self) -> int:
        return int((self.lam.detach() != 0).sum())

    def adapter_update(self) -> torch.Tensor:
        with torch.no_grad():
            return self.P.view(self.m, self.r0) @ (self.lam.view(-1, 1) * self.Q.view(self.r0, -1))


def adalora_modules(model: nn.Module):
    return [m for m in model.modules() if isinstance(m, AdaLoRAConv2d)]


def adapter_values(model: nn.Module) -> int:
    """Stored values of the kept triplets (P column, Q row and lambda per triplet)."""
    return sum(m.kept() * m.triplet_values for m in adalora_modules(model))


def budget_schedule(step: int, total: int, t_init: int, t_final: int, init_budget: float, target: float):
    """Cubic schedule of the reference implementation. Returns (budget, prune_now)."""
    if step <= t_init:
        return init_budget, False
    if step > total - t_final:
        return target, True
    frac = 1 - (step - t_init) / (total - t_final - t_init)
    return (init_budget - target) * frac ** 3 + target, True


class ByteRankAllocator:
    """Importance tracking and byte-budgeted pruning of AdaLoRA triplets."""

    def __init__(self, model: nn.Module, target_values: int, total_steps: int, t_init: int, t_final: int,
                 beta1: float = 0.85, beta2: float = 0.85):
        self.mods = adalora_modules(model)
        self.target = target_values
        self.init = sum(m.r0 * m.triplet_values for m in self.mods)
        if self.target > self.init:
            raise ValueError("target budget exceeds the initial triplets")
        self.total, self.t_init, self.t_final = total_steps, t_init, t_final
        self.b1, self.b2 = beta1, beta2
        self.ipt, self.unc = {}, {}

    @torch.no_grad()
    def _update_importance(self):
        for m in self.mods:
            for name in ("P", "lam", "Q"):
                p = getattr(m, name)
                if p.grad is None:
                    continue
                key = (id(m), name)
                cur = (p * p.grad).abs()
                if key not in self.ipt:
                    self.ipt[key] = torch.zeros_like(cur)
                    self.unc[key] = torch.zeros_like(cur)
                self.ipt[key].mul_(self.b1).add_((1 - self.b1) * cur)
                self.unc[key].mul_(self.b2).add_((1 - self.b2) * (cur - self.ipt[key]).abs())

    def _score(self, m, name):
        key = (id(m), name)
        if key not in self.ipt:
            return None
        return self.ipt[key] * self.unc[key]

    @torch.no_grad()
    def triplet_scores(self):
        out = []
        for m in self.mods:
            s_lam, s_p, s_q = self._score(m, "lam"), self._score(m, "P"), self._score(m, "Q")
            if s_lam is None:
                s = torch.zeros(m.r0, device=m.lam.device)
            else:
                s = s_lam + s_p.view(m.m, m.r0).mean(0) + s_q.view(m.r0, -1).mean(1)
            out.append(s)
        return out

    @torch.no_grad()
    def prune_to(self, budget_values: float):
        scores = self.triplet_scores()
        flat = [(float(s[i]), j, i) for j, s in enumerate(scores) for i in range(len(s))]
        flat.sort(key=lambda t: -t[0])
        used, keep = 0, [torch.zeros(m.r0, dtype=torch.bool, device=m.lam.device) for m in self.mods]
        for _, j, i in flat:
            c = self.mods[j].triplet_values
            if used + c <= budget_values:
                keep[j][i] = True
                used += c
        for m, k in zip(self.mods, keep):
            m.lam.masked_fill_(~k, 0.0)
        return used

    def step(self, step: int):
        """Call after optimizer.step(). Returns True once the final budget is enforced."""
        self._update_importance()
        budget, prune = budget_schedule(step, self.total, self.t_init, self.t_final, self.init, self.target)
        if prune:
            self.prune_to(budget)
        return step > self.total - self.t_final


def orth_penalty(model: nn.Module):
    mods = adalora_modules(model)
    return sum(m.orth_penalty() for m in mods) if mods else 0.0
