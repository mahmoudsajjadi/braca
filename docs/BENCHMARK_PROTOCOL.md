# Budgeted compression–adaptation benchmark: problem specification

A method-independent definition of the task evaluated in this repository, so that other methods can be compared
under the same rules. It is a proposal for this benchmark, not a community standard.

## Problem
Given pretrained weights {W_ℓ} (m_ℓ × n_ℓ), unlabeled and labeled adaptation data from a target domain, and a
**storage budget** B (bytes), produce a model whose stored representation fits B and maximizes target test
performance. Optionally a **training budget** T (bytes of trainable parameters + gradients + optimizer state,
or measured peak training memory) constrains adaptation.

## What counts toward storage (bytes, after training, as deployed)
- every stored value of every layer (dense, factored, quantized integers + scales/zero-points, sparse values);
- sparse indices and metadata (cheapest of CSR / COO / bitmap with the narrowest index type, or the format the
  method actually uses, whichever is larger);
- biases, normalization parameters and running statistics, and any layer left dense;
- shared tensors counted once. Singular values are counted if stored separately.
Report the analytical count **and** the serialized checkpoint size.

## Allowed
- Any deterministic function of the pretrained weights (truncation, quantization, pruning, whitening).
- Unlabeled target inputs from the local adaptation set (e.g., activation statistics, BN recalibration).
- Hyperparameter and split selection using the target **validation** set only.

## Not allowed
- Any use of target test data before the final single evaluation of each selected configuration.
- Counting hyperparameter candidates as replicates; dropping unfavourable seeds.

## Data splits (fixed by index; see `configs/experimental_protocol.yaml`)
- CIFAR-10-C: images 0–4999 adaptation pool (first n_loc of a seeded permutation), 5000–5999 validation,
  6000–9999 test; same indices for every corruption; source model trained on CIFAR-10 train only.
- Pima (OpenML 37): target = Age ≥ 40; WDBC: 200-record target site per seed with a seeded feature offset;
  label noise only on local train/validation labels.
- Matrix studies: seeds and generators in `experiments/denoising.py`, `experiments/synthetic.py`.

## Report
Per run: method, dataset/condition, seed, budget, bytes (analytical, serialized), selected ranks per layer,
validation and test metric, trainable parameters, selection time. Summaries: mean, SD, t-CI over seeds, paired
differences against a reference method on identical splits. Pareto plots of metric vs bytes over ≥ 3 budgets.

## Required references in a comparison
No adaptation (dense and compressed), BN recalibration only (CNNs), full fine-tuning, LoRA on the dense model
(unbudgeted), at least one compress-then-adapt baseline (SVD or quantized base + LoRA), uniform rank split,
validation-selected split, a fully trainable model of the same storage.

## Adding a method
Implement a builder returning (model, analytical_bytes) and call it from `experiments/tabular.py` or
`experiments/cifar_adapt.py` using the same `select_lr`/`adapt_select` helpers; write results to a new folder
under `results/` (published result folders are never overwritten).
