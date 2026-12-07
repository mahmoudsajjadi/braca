# When to Compress and When to Adapt: Rank and Precision Tradeoffs Under Fixed Storage Budgets

[![Project Page](https://img.shields.io/badge/project-page-0b5fff.svg)](https://mahmoudsajjadi.github.io/braca/)

[![Preprint DOI](https://img.shields.io/badge/preprint-10.20944%2Fpreprints202612.0440.v1-b31b1b.svg)](https://doi.org/10.20944/preprints202612.0440.v1)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**TL;DR.** When a pretrained model must fit a storage budget *and* adapt to new data, the budget has to be split
between a frozen low-rank compression of the weights and trainable low-rank adapters. BRaCA prices every base and
adapter rank unit of every layer in bytes and buys the best estimated gain per byte, with adapter gains discounted by
a noise floor estimated from the adaptation data. `braca-calc` prints that layerwise plan, with exact byte counts,
for any PyTorch model.

<p align="center">
  <img src="results/figures/fig_cifar_storage.png" width="720"
       alt="CIFAR-10-C: test accuracy against stored bytes for BRaCA with fp32 and 4-bit bases and the baselines">
</p>

## Quickstart

```bash
git clone https://github.com/mahmoudsajjadi/braca.git && cd braca
pip install -e ".[torch]"
braca-calc --model resnet18 --budget-mib 3.5 --bits 4
```

`braca-calc` prints, for every compressible layer, the frozen base rank `k` (or `dense`), the adapter rank `r` and
their bytes, then the fixed storage, the total against the budget and the size relative to the dense fp32 model.
Useful options:

| Option | Meaning |
|---|---|
| `--model` | `resnet18-cifar`, `vit-tiny-cifar`, any torchvision model name, or `package.module:attribute` |
| `--weights my.pt` | load a trained `state_dict` (plans of untrained weights are uninformative) |
| `--budget-mib` / `--budget-frac` | total budget in MiB, or a share of the dense fp32 compressible weights plus fixed storage |
| `--bits` | base precision: `32` (fp32) or `2`–`8`; adapters are always fp32 |
| `--gains gains.json` | per-layer base and adapter gains from adaptation data: the full BRaCA split |
| `--adapter-rank` | without gains: fixed fp32 adapter rank per layer, base filled by singular-value energy |
| `--json` | machine-readable plan |

Without `--gains` the calculator has no adaptation data, so it reserves a fixed adapter rank and allocates the base
by each layer's relative singular-value energy; that is a storage plan, not the split BRaCA would estimate from data.
The same plan from Python:

```python
from braca.calc import load_model, plan_model, format_plan
plan = plan_model(load_model("resnet18-cifar", weights="resnet18_cifar10.pt"), budget_bytes=4_567_233, bits=4)
print(format_plan(plan))
```

### Layerwise storage planning

Use the same checkpoint and budget and run separately with each candidate --bits
value to compare feasible layer ranks. The selected precision is supplied by the
user and applies to all compressed bases in that plan. With --gains, the greedy
allocator prices base and adapter rank units from the supplied gains. Request
--json to compare ranks and byte totals programmatically.

### Matrix crossover and certificates

Run the illustrative input from the package directory:

    braca-calc --matrix-plan examples/matrix_plan.json

Supply matrix dimensions, an exact byte budget, base and adapter precisions,
the full singular spectrum, and marginal adapter gains in squared error units.
The calculator searches factor ranks under the byte cap for the supplied additive
objective. The base comparison holds the chosen adapter bytes fixed, then compares
the modeled reconstruction error at the largest affordable candidate and fp32 ranks.
Provide per-factor rounding steps for the candidate precision. To obtain an
a posteriori certificate, additionally supply base_column_error_norms and
base_row_error_norms from rounded factors. The layout excludes dense switching and
unmodeled tensors. The error objective does not estimate downstream accuracy.

The PEFT recipe in examples/peft_braca_recipe.py maps an exported adapter rank to
LoraConfig for a supported linear module. Prepare the compressed base and enforce
adapter dtype or packing separately. A zero adapter rank skips PEFT attachment.
With PEFT available, write the calculator output to plan.json and run
python examples/peft_braca_recipe.py plan.json q_proj --alpha 4, substituting the
actual linear module and intended scaling. [PEFT adapter parameters](https://huggingface.co/docs/peft/en/package_reference/lora)

### Reproduce the manuscript figures

From the package directory, run:

    python scripts/reproduce_figures_from_csv.py --output reproduced_figures

This uses the saved CSV and metadata files on CPU and writes the Letter and
extended report figures to the requested directory.

### Task shift and held-out checkpoints

The protocol records the model revisions, nested adaptation subsets and byte
accounting for amendments 2.1 through 2.9 (2.5 and 2.7 were registered but not run;
the 2.7 gates failed). Source checkpoint and dataset provenance is recorded in the
project evidence ledger. To run the extended experiments locally, use the packages
in requirements-upgrade.txt, place the public checkpoint and parquet files under the
BRACA_CACHE/upgrade directory, and run the corresponding experiment scripts. They
write separate per-cell checkpoints under results/upgrade. The run verifier reports
partial coverage, infeasible byte caps and unavailable controls explicitly.

Task shift regime map (amendments 2.6, 2.8, 2.9). With 4-bit base factors and fp32
adapters on all attention and MLP projections, layerwise BRaCA and the uniform split
spend the same adapter bytes and choose the adapter share from the same validation
fits. On DistilBERT with 200 to 500 examples at 5 and 8 percent caps, where no dense
4-bit, NF4 or 4-bit LoftQ base fits, layerwise placement gained 1.9 to 5.1 points on
AG News (five seeds) and 3.1 to 9.6 points on SST-2, and 9.9 to 19.0 points over
learning-rate tuned AdaLoRA. Attention-only LoRA with the same bytes matched it,
dense 3-bit LoRA led once it fit (10 and 12.5 percent), and on Qwen2.5-0.5B (three
seeds) the two placements were not consistently ordered. The frozen one-pass pricing
chose no adapter on DistilBERT under task shift. Every number is traced in
`docs/CLAIMS_REGISTRY.md`; per-cell contrasts are in
`results/upgrade/task_shift_regimes/summary.md`.

<p align="center">
  <img src="results/figures/fig_task_regimes.png" width="720"
       alt="Layerwise BRaCA minus the uniform split at equal adapter bytes by cap and adaptation size">
</p>

```bash
python experiments/task_shift_regimes.py --model distilbert   # amendment 2.6, resumes from saved cells
python experiments/task_shift_regimes.py --model decoder      # Qwen2.5-0.5B
python experiments/stage2_overnight.py                        # gates (2.7), SST-2 (2.8), tuned AdaLoRA (2.9)
python scripts/analyze_task_shift_regimes.py
python scripts/verify_upgrade_runs.py
```

## Byte accounting

| Stored part | Bytes for an `m x n` layer (convolutions reshaped to `out x in*kh*kw`) |
|---|---|
| fp32 base, per rank unit | `4 (m + n)` |
| q-bit base, per rank unit | `ceil(q (m + n) / 8) + 8` (one fp32 scale per factor vector) |
| dense q-bit base | `ceil(q m n / 8) + 4 m` (one fp32 scale per output row) |
| magnitude-pruned base | kept values (fp32 or packed q-bit) + indices (cheapest of CSR, COO, bitmap; narrowest index type) |
| adapter, per rank unit | `4 (m + n)` (fp32) |
| everything else | fp32 (stem, classifier, biases, normalization parameters and statistics) |

## Results

Mean test accuracy (%) over 15 cells (5 corruptions or noises x 3 seeds), 1,000 local labelled samples per cell,
budget as a share of the dense fp32 bytes of the compressible layers. Generated from `results/` by
`scripts/export_macros.py`; every number in the paper is traced to its files in `docs/CLAIMS_REGISTRY.md`.

<!-- RESULTS:START -->
| Benchmark | Budget | BRaCA 4-bit | BRaCA fp32 | Quantized + LoRA | Magnitude + LoRA 4-bit | Magnitude + LoRA fp32 | Validation split 4-bit | Validation split fp32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10-C, ResNet-18 | 5% | 82.8 | 54.6 | n/f | 81.6 | 64.4 | **83.2** | 60.3 |
| CIFAR-10-C, ResNet-18 | 8% | 83.1 | 76.0 | 71.6 | 83.1 | 70.8 | **83.7** | 72.3 |
| CIFAR-10-C, ResNet-18 | 10% | 83.4 | 79.1 | 71.8 | 83.4 | 75.2 | **83.7** | 76.4 |
| CIFAR-10-C, ResNet-18 | 12.5% | 83.3 | 80.7 | 82.9 | 83.4 | 78.1 | **83.8** | 79.4 |
| CIFAR-10-C, ResNet-18 | 20% | 83.0 | 82.4 | 83.5 | 83.4 | 82.1 | **83.8** | 82.3 |
| CIFAR-10-C, ResNet-18 | 35% | not run | 83.3 | **83.4** | not run | 83.2 | not run | 83.3 |
| Speech Commands, CNN | 10% | **81.2** | 40.7 | 66.1 | 81.0 | 67.2 | 80.5 | 62.0 |
| Speech Commands, CNN | 20% | 81.6 | 76.4 | **81.7** | 81.7 | 76.6 | 81.1 | 75.8 |
| Speech Commands, CNN | 35% | 81.3 | 80.0 | **81.8** | 81.7 | 78.1 | 81.6 | 79.5 |
| CIFAR-10-C, ViT-Tiny | 5% | 57.7 | 21.2 | n/f | 39.6 | 30.5 | **57.8** | 25.9 |
| CIFAR-10-C, ViT-Tiny | 8% | 59.8 | 29.1 | n/f | 50.3 | 32.7 | **62.7** | 29.0 |
| CIFAR-10-C, ViT-Tiny | 10% | 61.1 | 28.8 | 47.4 | 57.7 | 37.2 | **63.3** | 31.1 |
| CIFAR-10-C, ViT-Tiny | 20% | **65.1** | 42.9 | 64.4 | 64.4 | 51.9 | 64.8 | 57.4 |

Bold: highest mean in the row. n/f: a dense quantized base with a rank-4 adapter does not fit the budget at 2 bits or more. not run: the method was not run at that budget.

[ViT-Tiny accuracy and paired differences on CIFAR-10-C](results/figures/fig_vit_storage.pdf).
<!-- RESULTS:END -->

The paper reports the cases where BRaCA does not win as plainly as those where it does: with fp32 factors it trails
pruned or quantized bases at several budgets, and with larger budgets a dense quantized base with a small adapter
matches or beats a quantized low-rank base.

## Reproduce

```bash
python -m pytest                                                       # unit tests (CPU)
python scripts/run_quick_demo.py                                       # five-second demo of the split rule
python scripts/run_all_experiments.py --config configs/paper.yaml      # all studies (CIFAR and speech need a GPU)
python scripts/verify_runs.py                                          # completeness, duplicates, byte caps
python scripts/generate_figures.py && python scripts/export_macros.py && python scripts/claims_registry.py
```

Individual network studies (each resumes where it stopped):

```bash
python experiments/cifar_source.py                                     # ResNet-18 source model
python experiments/cifar_adapt.py && python experiments/cifar_adapt_v13.py
python experiments/cifar_budget5.py --frac 0.05 --tag b05 --protocol 1.6
python experiments/cifar_qbraca.py --bits 4 --reuse_diag               # BRaCA with a 4-bit base
python experiments/cifar_qbaselines.py --bits 4 --fracs 0.05,0.08,0.1  # 4-bit baselines
python experiments/vit_source.py --epochs 100                          # ViT-Tiny source model
python experiments/vit_adapt.py --group main && python experiments/vit_adapt.py --group qbase
python experiments/speech_source.py && python experiments/speech_adapt.py
```

Data are not redistributed. Set `BRACA_CACHE` to a folder containing `cifar10/` and `CIFAR-10-C/` (CIFAR-10-C:
Hendrycks and Dietterich, 2019) and `speech/raw/` with the extracted Speech Commands v0.02 archive (Warden, 2018;
its SHA-256 is recorded in `experiments/speech_common.py`). CIFAR checksums are in `data/` and are checked on load. The protocol (seeds, splits, budgets, grids) is frozen in
`configs/experimental_protocol.yaml`, and every later amendment is listed there with its reason. Exact package
versions: `requirements-paper.txt`. Hardware used: one RTX 4070 desktop GPU.

## Research checks and local calculator

The precision experiment separates a modeled crossover sign, a deterministic weight
error certificate, and downstream accuracy. Recreate the diagnostic tables and the
small exact-allocation example with these commands after the experiment outputs are
available. The payload check exercises factor and dense byte counts and integer
round trips for individual tensors.

```sh
python scripts/precision_diagnostics.py
python scripts/audit_allocation.py
python scripts/check_exact_allocation.py
python scripts/check_packed_payload.py
```

Open [the local project page](docs/index.html) for the schematics, measured figures,
and single-matrix storage calculator. The calculator estimates rank capacity from
factor precision and modeled bytes.

## Package layout

| Module | Contents |
|---|---|
| `braca.calc` | `braca-calc` command and `plan_model` |
| `braca.allocation` | fp32 greedy byte allocator, uniform and compress-then-adapt baselines |
| `braca.qbraca` | q-bit base accounting, allocator and quantized baselines |
| `braca.recovery` | fixed-rank Stein risk estimate of every split, adapter gains |
| `braca.adapters` | `BudgetedLinear`, `BudgetedConv2d` (low-rank, dense, quantized, sparse bases + LoRA) |
| `braca.memory`, `braca.budget` | storage, sparse-index and memory accounting; model audit |
| `braca.models` | ResNet-18 (CIFAR stem) and ViT-Tiny used in the paper |

## Limitations

- The theory bounds the error of adapted weight matrices, not the accuracy of a trained network.
- The layerwise rule is a heuristic; it is not invariant to function-preserving rescaling of hidden units.
- Memory and latency were measured on a desktop GPU, not on embedded devices.
- Supported layers: `nn.Linear` and `nn.Conv2d` with `groups=1`.
- Under task shift the frozen one-pass pricing selected no adapter; choose the adapter share on validation there.
  Task shift results use three to five seeds, and their intervals are descriptive.

## External checkpoint and CIFAR-100 transfer

Run these from the BRaCA package root with the experiment dependencies installed.

~~~sh
python experiments/heldout_precision.py
python experiments/precision_compute.py
python experiments/packed_inference.py
python experiments/cifar100_transfer.py
python experiments/cifar100_residual.py
python experiments/cifar100_timed_loftq.py
python experiments/cifar100_timed_loftq.py --original-cap
python scripts/summarize_transfer.py
python scripts/audit_review.py
python scripts/verify_runs.py
~~~

The checkpoint runner checks the TorchVision ResNet-50 V2 SHA-256 and writes the
packed checkpoint to the data cache. The transfer runner checks the CIFAR-100 archive
and uses its official test split. The timing comparison matches training examples
and the configured storage cap. The timing rows include planning and validation.
The archive size describes storage on disk. See the result CSVs and protocol
amendments 1.18 to 1.20 for the scope of each comparison.

## Citation

```bibtex
@misc{sajjadi2026braca,
  author = {Sajjadi Mohammadabadi, Seyed Mahmoud},
  title  = {When to Compress and When to Adapt: Rank and Precision Tradeoffs Under Fixed Storage Budgets},
  year   = {2026},
  note   = {Code: https://github.com/mahmoudsajjadi/braca}
}

@misc{sajjadi2026jointlowrank,
  author = {Sajjadi Mohammadabadi, Seyed Mahmoud},
  title  = {Joint Low-Rank Matrix Compression and Adaptation for Resource-Constrained {IoT} Edge Devices},
  year   = {2026},
  howpublished = {Preprints.org},
  doi    = {10.20944/preprints202612.0440.v1},
  note   = {Earlier version}
}
```

Software metadata: `CITATION.cff`.

## License

MIT (see `LICENSE`).
