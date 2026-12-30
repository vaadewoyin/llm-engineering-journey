# Shared experiment utilities

Modules 05–07 use an editable local dependency. Keep this directory alongside the numbered projects. Each project lockfile resolves its own environment.

- [Evaluation](src/shared/evaluation.py) selects paper groups when IDs exist and computes full-sequence perplexity from the total negative log likelihood divided by the count of shifted token targets.
- [Data](src/shared/data.py) validates concrete splits and renders chat templates.
- [Memory](src/shared/memory.py) records CUDA allocation and reservation in GiB.
- [Reporting](src/shared/reporting.py) distinguishes missing metrics, zeros, best loss and last recorded loss.
- [Tests](tests/test_evaluation.py) use a small synthetic model and local examples.

The original shared JSON includes planning values for the hardware, split ratio and evaluation path. Module 07 reads its seed. The actual dataset comes from the split names used in the scripts.
