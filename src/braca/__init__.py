"""BRaCA: Budgeted Rank Compression and Adaptation.

Tools for dividing a fixed storage budget between a frozen low-rank compression of
pretrained weights and trainable low-rank adapters, within and across layers.
NumPy modules (compression, memory, sensing, recovery, allocation, metrics) do not
require PyTorch; ``braca.adapters`` does.
"""
from . import allocation, compression, memory, metrics, recovery, sensing

__version__ = "0.1.0.dev0"
__all__ = ["allocation", "compression", "memory", "metrics", "recovery", "sensing", "__version__"]
