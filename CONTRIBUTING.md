# Contributing

Bug reports, reproduction attempts (successful or not) and new methods for the benchmark are welcome.

- Run `python -m pytest` before opening a pull request; add a test for every bug fix.
- New benchmark methods: add a builder in `experiments/tabular.py` or `experiments/cifar_adapt.py` that
  returns a model and its analytical storage in bytes (values, indices and metadata), use the protocol's
  seeds, splits and validation-only selection, and report per-run results. Results already published with
  the paper are never overwritten; new comparisons are added as separately versioned result folders.
- Report unfavourable comparisons as well as favourable ones.
