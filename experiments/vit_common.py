"""Compact vision transformer for CIFAR-10 (protocol amendment 1.13); the definition lives in src/braca/models.py.

Every linear map of the transformer blocks (Q/K/V, attention output, both MLP layers) is a bias-free 1x1 convolution on
tokens laid out as (batch, channels, tokens, 1), the same function as nn.Linear, so the storage accounting, allocator
and budgeted layers of the CIFAR-10-C study are reused unchanged. The patch embedding (``conv1``), class token,
positions, LayerNorms and the classifier ``fc`` are fixed storage.
"""
from braca.models import Attention, Block, TokenLayerNorm, ViTTiny  # noqa: F401
