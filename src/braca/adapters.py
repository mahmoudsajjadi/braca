"""PyTorch layers: frozen compressed base + trainable low-rank (and optional sparse) adapter.

Forward passes are factorised: a rank-k base computes (x V^T) U^T and the adapter
(x A^T) B^T, so no dense m x n matrix is materialised (``merge()`` builds the dense
weight explicitly when merged inference is wanted).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


_SVD_CACHE: dict = {}


def _full_svd(W: torch.Tensor):
    """Thin SVD in float64, memoised by tensor content fingerprint (shape + a few statistics) so that
    rebuilding many budgeted models from the same pretrained weights does not repeat the SVD."""
    Wc = W.detach()
    key = (tuple(Wc.shape), float(Wc.double().sum()), float(Wc.double().abs().sum()), float(Wc.flatten()[0]),
           float(Wc.flatten()[-1]))
    if key not in _SVD_CACHE:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        U, S, Vh = torch.linalg.svd(Wc.to(dev, torch.float64), full_matrices=False)
        _SVD_CACHE[key] = (U.cpu(), S.cpu(), Vh.cpu())
    return _SVD_CACHE[key]


def _svd_factors(W: torch.Tensor, k: int):
    """W (m, n) -> U (m, k) with singular values absorbed, V (k, n)."""
    if k == 0:
        return W.new_zeros(W.shape[0], 0), W.new_zeros(0, W.shape[1])
    U, S, Vh = _full_svd(W)
    return (U[:, :k] * S[:k]).to(W.device, W.dtype), Vh[:k].to(W.device, W.dtype)


LOWRANK_MODES = ("lowrank", "lowrank_trainable", "lowrank_random")


def _random_factors(W: torch.Tensor, k: int, seed: int = 0):
    """Negative control: the top-k singular values of W with random orthonormal singular vectors."""
    if k == 0:
        return W.new_zeros(W.shape[0], 0), W.new_zeros(0, W.shape[1])
    S = _full_svd(W)[1][:k].double()
    g = torch.Generator().manual_seed(seed)
    Qu, _ = torch.linalg.qr(torch.randn(W.shape[0], k, generator=g, dtype=torch.double))
    Qv, _ = torch.linalg.qr(torch.randn(W.shape[1], k, generator=g, dtype=torch.double))
    return (Qu * S).to(W.dtype), Qv.T.contiguous().to(W.dtype)


def quantize_rows(W2: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric round-to-nearest quantization with one fp32 scale per output row (fake-quantized:
    returns the dequantized tensor; storage is mn*bits/8 + 4m bytes)."""
    qmax = 2 ** (bits - 1) - 1
    scale = W2.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax
    return (torch.round(W2 / scale).clamp(-qmax - 1, qmax) * scale).to(W2.dtype)


class BudgetedLinear(nn.Module):
    """y = base(x) + scale * B A x (+ S x) + bias.

    base_mode: 'lowrank' (rank-k SVD factors), 'dense' (frozen full matrix),
    'sparse' (frozen magnitude-pruned matrix with a fixed mask), 'none'."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, base_mode: str = "lowrank", k: int = 0,
                 r: int = 0, sparse_nnz: int = 0, base_nnz: int = 0, alpha: float | None = None, train_bias: bool = True,
                 bits: int = 8, seed: int = 0):
        super().__init__()
        m, n = weight.shape
        self.m, self.n, self.k, self.r, self.base_mode = m, n, k, r, base_mode
        W = weight.detach().clone()
        if base_mode in LOWRANK_MODES:
            U, V = _random_factors(W, k, seed) if base_mode == "lowrank_random" else _svd_factors(W, k)
            if base_mode == "lowrank_trainable":
                self.U, self.V = nn.Parameter(U.contiguous()), nn.Parameter(V.contiguous())
            else:
                self.register_buffer("U", U.contiguous())
                self.register_buffer("V", V.contiguous())
        elif base_mode == "dense":
            self.register_buffer("Wd", W)
        elif base_mode == "quant":
            self.bits = bits
            self.register_buffer("Wd", quantize_rows(W, bits))
        elif base_mode == "sparse":
            flat = W.abs().flatten()
            mask = torch.zeros_like(flat, dtype=torch.bool)
            if base_nnz > 0:
                mask[torch.topk(flat, base_nnz).indices] = True
            self.register_buffer("Ws", (W.flatten() * mask).view(m, n))
            self.base_nnz = base_nnz
        elif base_mode != "none":
            raise ValueError(base_mode)
        self.bias = nn.Parameter(bias.detach().clone(), requires_grad=train_bias) if bias is not None else None
        if r > 0:
            # LoRA convention: A random (Kaiming-uniform), B zero; product starts at zero.
            self.A = nn.Parameter(torch.empty(r, n, dtype=W.dtype))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.B = nn.Parameter(torch.zeros(m, r, dtype=W.dtype))
        self.scale = (alpha / r) if (alpha and r) else 1.0
        self.sparse_nnz = sparse_nnz
        if sparse_nnz > 0:
            self.S = nn.Parameter(torch.zeros(m, n, dtype=W.dtype))

    def base_forward(self, x):
        if self.base_mode in LOWRANK_MODES:
            return (x @ self.V.T) @ self.U.T if self.k > 0 else x.new_zeros(*x.shape[:-1], self.m)
        if self.base_mode in ("dense", "quant"):
            return x @ self.Wd.T
        if self.base_mode == "sparse":
            return x @ self.Ws.T
        return x.new_zeros(*x.shape[:-1], self.m)

    def forward(self, x):
        y = self.base_forward(x)
        if self.r > 0:
            y = y + self.scale * ((x @ self.A.T) @ self.B.T)
        if self.sparse_nnz > 0:
            y = y + x @ self.S.T
        if self.bias is not None:
            y = y + self.bias
        return y

    @torch.no_grad()
    def project_sparse(self):
        """Hard-threshold the sparse adapter to exactly ``sparse_nnz`` entries."""
        if self.sparse_nnz > 0:
            flat = self.S.abs().flatten()
            keep = torch.topk(flat, min(self.sparse_nnz, flat.numel())).indices
            mask = torch.zeros_like(flat, dtype=torch.bool)
            mask[keep] = True
            self.S.mul_(mask.view_as(self.S))

    @torch.no_grad()
    def merge(self) -> torch.Tensor:
        """Dense effective weight (materialises an m x n matrix)."""
        if self.base_mode in LOWRANK_MODES:
            W = self.U @ self.V if self.k > 0 else torch.zeros(self.m, self.n, device=self.U.device, dtype=self.U.dtype)
        elif self.base_mode in ("dense", "quant"):
            W = self.Wd.clone()
        elif self.base_mode == "sparse":
            W = self.Ws.clone()
        else:
            W = torch.zeros(self.m, self.n)
        if self.r > 0:
            W = W + self.scale * self.B @ self.A
        if self.sparse_nnz > 0:
            W = W + self.S
        return W

    def adapter_update(self) -> torch.Tensor:
        with torch.no_grad():
            D = torch.zeros(self.m, self.n, device=self.bias.device if self.bias is not None else "cpu")
            if self.r > 0:
                D = D + self.scale * self.B @ self.A
            if self.sparse_nnz > 0:
                D = D + self.S
            return D


class BudgetedConv2d(nn.Module):
    """Conv layer with weight reshaped to (out, in*kh*kw). A rank-k base is implemented as a
    k-channel kxk convolution followed by a 1x1 convolution (no dense kernel is formed);
    the adapter has the same structure with rank r."""

    def __init__(self, conv: nn.Conv2d, base_mode: str = "lowrank", k: int = 0, r: int = 0, alpha: float | None = None,
                 base_nnz: int = 0, bits: int = 8, seed: int = 0):
        super().__init__()
        assert conv.groups == 1, "grouped convolutions are not supported"
        W = conv.weight.detach().clone()
        out, cin, kh, kw = W.shape
        self.m, self.n = out, cin * kh * kw
        self.k, self.r, self.base_mode = k, r, base_mode
        self.stride, self.padding, self.dilation = conv.stride, conv.padding, conv.dilation
        self.ksize = (kh, kw)
        self.cin = cin
        W2 = W.view(out, -1)
        if base_mode in LOWRANK_MODES:
            U, V = _random_factors(W2, k, seed) if base_mode == "lowrank_random" else _svd_factors(W2, k)
            U, V = U.view(out, k, 1, 1).contiguous(), V.view(k, cin, kh, kw).contiguous()
            if base_mode == "lowrank_trainable":
                self.U, self.V = nn.Parameter(U), nn.Parameter(V)
            else:
                self.register_buffer("U", U)
                self.register_buffer("V", V)
        elif base_mode == "dense":
            self.register_buffer("Wd", W)
        elif base_mode == "quant":
            self.bits = bits
            self.register_buffer("Wd", quantize_rows(W2, bits).view_as(W))
        elif base_mode == "sparse":
            flat = W2.abs().flatten()
            mask = torch.zeros_like(flat, dtype=torch.bool)
            if base_nnz > 0:
                mask[torch.topk(flat, base_nnz).indices] = True
            self.register_buffer("Ws", (W2.flatten() * mask).view_as(W))
            self.base_nnz = base_nnz
        self.bias = nn.Parameter(conv.bias.detach().clone()) if conv.bias is not None else None
        if r > 0:
            self.A = nn.Parameter(torch.empty(r, cin, kh, kw))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.B = nn.Parameter(torch.zeros(out, r, 1, 1))
        self.scale = (alpha / r) if (alpha and r) else 1.0

    def _conv(self, x, w):
        return F.conv2d(x, w, None, self.stride, self.padding, self.dilation)

    def forward(self, x):
        if self.base_mode in LOWRANK_MODES:
            y = F.conv2d(self._conv(x, self.V), self.U) if self.k > 0 else None
        elif self.base_mode in ("dense", "quant"):
            y = self._conv(x, self.Wd)
        elif self.base_mode == "sparse":
            y = self._conv(x, self.Ws)
        else:
            y = None
        if self.r > 0:
            a = F.conv2d(self._conv(x, self.A), self.B) * self.scale
            y = a if y is None else y + a
        if y is None:
            h = (x.shape[2] + 2 * self.padding[0] - self.dilation[0] * (self.ksize[0] - 1) - 1) // self.stride[0] + 1
            w = (x.shape[3] + 2 * self.padding[1] - self.dilation[1] * (self.ksize[1] - 1) - 1) // self.stride[1] + 1
            y = x.new_zeros(x.shape[0], self.m, h, w)
        if self.bias is not None:
            y = y + self.bias.view(1, -1, 1, 1)
        return y

    def adapter_update(self) -> torch.Tensor:
        with torch.no_grad():
            if self.r == 0:
                return torch.zeros(self.m, self.n)
            return self.scale * self.B.view(self.m, self.r) @ self.A.view(self.r, -1)


def trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def replace_modules(model: nn.Module, builders: dict) -> nn.Module:
    """Replace named submodules: builders maps qualified name -> callable(old_module) -> new_module."""
    for name, build in builders.items():
        parent = model
        parts = name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], build(getattr(parent, parts[-1])))
    return model
