"""Network definitions used in the paper (PyTorch).

``resnet18_cifar``: torchvision ResNet-18 with a CIFAR stem (3x3 stem convolution, no max pooling).
``ViTTiny``: compact vision transformer (ViT-Tiny shape: width 192, depth 12, 3 heads, MLP ratio 4, 4x4 patches).
Its Q/K/V, attention-output and MLP linear maps are bias-free 1x1 convolutions on tokens laid out as
(batch, channels, tokens, 1), the same function as nn.Linear, so every budgeted layer of this package applies to it.
The patch embedding is named ``conv1`` and the classifier ``fc``, as in ResNet-18.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenLayerNorm(nn.LayerNorm):
    """LayerNorm over the channel axis of a (B, C, N, 1) token map."""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Conv2d(dim, 3 * dim, 1, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x):
        b, c, n, _ = x.shape
        q, k, v = self.qkv(x).view(b, 3, self.heads, c // self.heads, n).permute(1, 0, 2, 4, 3)
        o = F.scaled_dot_product_attention(q, k, v)  # (b, heads, n, d)
        return self.proj(o.permute(0, 1, 3, 2).reshape(b, c, n, 1))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio):
        super().__init__()
        self.norm1 = TokenLayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = TokenLayerNorm(dim)
        self.fc1 = nn.Conv2d(dim, mlp_ratio * dim, 1, bias=False)
        self.fc2 = nn.Conv2d(mlp_ratio * dim, dim, 1, bias=False)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class ViTTiny(nn.Module):
    def __init__(self, num_classes=10, dim=192, depth=12, heads=3, mlp_ratio=4, patch=4, image=32):
        super().__init__()
        self.conv1 = nn.Conv2d(3, dim, patch, patch)  # patch embedding (fixed, like the ResNet stem)
        n = (image // patch) ** 2
        self.cls = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.pos = nn.Parameter(torch.randn(1, dim, n + 1, 1) * 0.02)
        self.blocks = nn.Sequential(*[Block(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = TokenLayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        t = self.conv1(x).flatten(2).unsqueeze(-1)  # (B, dim, n, 1)
        t = torch.cat([self.cls.expand(t.shape[0], -1, -1, -1), t], dim=2) + self.pos
        return self.fc(self.norm(self.blocks(t))[:, :, 0, 0])

    def fixed_values(self):
        """Stored values outside the compressible layers: patch embedding, class token, positions, LayerNorms, head."""
        v = sum(p.numel() for p in self.conv1.parameters()) + self.cls.numel() + self.pos.numel()
        v += sum(p.numel() for m in self.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters())
        return v + sum(p.numel() for p in self.fc.parameters())



def resnet18_cifar(num_classes=10):
    import torchvision

    m = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    m.maxpool = nn.Identity()
    return m
