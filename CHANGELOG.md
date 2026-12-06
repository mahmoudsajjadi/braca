# Changelog

## 0.1.0.dev0 (unreleased)
- Core package: truncation, activation-weighted truncation, magnitude pruning, sparse storage accounting.
- Measurement operators (Gaussian, Rademacher, entry sampling, rank-one), singular value projection.
- Split risk estimate (Stein-type) and divergence of rank truncation; noise-level estimate.
- Byte-priced greedy layerwise allocation; uniform and sequential baselines.
- PyTorch layers with low-rank, dense, quantized, magnitude-pruned, random-direction or trainable bases plus adapters.
- Budget calculator and model audit (`python -m braca.budget`).
- Experiments: denoising, sensing, RPCA, tabular shift adaptation, ResNet-18 on CIFAR-10-C, memory profiling.
- `braca-calc` command (`braca.calc`): layerwise base/adapter plan of any PyTorch model under a byte budget, fp32 or
  2-8-bit base, data-free or from supplied gains, text or JSON output.
- Quantized-base accounting and allocator (`braca.qbraca`): BRaCA with a q-bit base, and q-bit versions of the
  validation-selected split and magnitude pruning with LoRA.
- `braca.models`: ResNet-18 (CIFAR stem) and ViT-Tiny with token-wise 1x1 linear maps.
- Experiments: Speech Commands keyword spotting, 4-bit BRaCA (CIFAR-10-C, speech, 250 local images), 4-bit baselines,
  ViT-Tiny on CIFAR-10-C.
