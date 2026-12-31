# Engineering review

This archive preserves experiments through module 07. Module 08 contained two empty files when reviewed. No alignment model was trained or evaluated in this repository. The empty roadmap entries for modules 09–14 were removed from the review branch. The [original design template](DESIGN_TEMPLATE.md) and planning notes remain as records of the learning process.

## What changed and how to check it

| Area | Finding and correction | Verification |
|---|---|---|
| 01 | Validation accuracy persisted across epochs. Both training and validation averaged batch means equally. Reset metrics per pass, weight by samples, seed initialization and move the model before creating the optimizer. | [Unequal batches and repeated evaluation](01-mlp-trainer/tests/test_trainer.py) |
| 02 | A fully masked attention row could produce NaNs. Mask before and after softmax and suppress the projection bias on blocked rows. Correct uneven-batch losses. | [Forward and backward checks](02-transformer-from-scratch/tests/test_attention.py) and [evaluation](02-transformer-from-scratch/tests/test_encoder_positional.py) |
| 03 | Tests invoked a missing command and relied on generated prose. Config-file streaming could hide output. Use the actual command, test the loaded flags, trim by token count and synchronize GPU timing. | [CLI contract](03-llm-inference-cli/tests/test_cli.py) and [offline integration](03-llm-inference-cli/tests/test_local_model.py) |
| 04 | Importing modules could load a model, start tracking or upload data. Resume logic counted accepted rows and restarted at the beginning. Separate entry points and checkpoint complete paper records. | [Restart test](04-arxiv-qa-dataset/tests/test_generator.py) and [filter tests](04-arxiv-qa-dataset/tests/test_quality_filter.py) |
| 05 | The trainer always selected the first rate. Decoded string slicing could truncate answers. Select rates explicitly, save independently and slice token IDs. | [Training entry point](05-sft-experiment/scripts/main.py) and [original scores](05-sft-experiment/scoring.md) |
| 05–06 | Equal weight per example distorted corpus perplexity. Group validation by paper when possible and count the targets predicted after shifting. | [Shared tests](shared/tests/test_evaluation.py) |
| 07 | Missing measurements became zero. Best and last validation losses could refer to different weights. Preserve missing values and report checkpoint metrics separately. | [Reporting code](shared/src/shared/reporting.py) and [limitations](07-efficient-finetuning-analysis/POSTMORTEM.md) |
| Concrete pipeline | Chunk order and token accounting could drift. Hash-dependent set order undermined stable splits. Verdicts could transfer between answers. Preserve paragraph order, partition ordered paper IDs and bind judgments to the answer and source. Remove the insecure TLS retry. | [Pipeline tests](concrete-papers-data-pipeline/tests/test_pipeline.py) |

## Interpreting the evidence

- **Perplexity.** The historic calculation exponentiated the arithmetic mean of per-example cross-entropies. The revised calculation multiplies each mean loss by its number of predicted tokens, sums those contributions and divides by total predicted tokens before exponentiation. Both include prompt tokens. No historical perplexities were converted.
- **Independence.** Modules 05–06 originally split by example. Without source IDs, the original data cannot rule out related questions across splits. New grouped validation targets 50 pairs and may exceed that size to keep a whole paper together. These are checkpoint-selection sets.
- **Concrete data.** The local JSONL files contain 222 training and 55 validation paper IDs. The check found no cross-split exact match in the five normalized fields it evaluates. Neither a semantic duplicate search nor a paper-family audit was performed. The recorded training count differs from the local snapshot by one pair.
- **Manual scores.** Recomputing the totals in the scoring sheet gives 64 and 63 over the same ten examples. The original outputs cannot be reconstructed from that sheet. The scores alone do not identify the cause of poor grounding.
- **Compute.** Module 07 changed learning rate between the two 1.7B runs. The 8B experiment also changed model size and quantization. The measured memory and runtime trade-offs describe those specific runs.

## Reproduction boundary

Use the [root verification steps](README.md#verification). The CPU checks exercise local processing, model computations and metric arithmetic. They also check Python syntax, selected Ruff rules, notebook JSON structure and eight uv lockfiles. Historical notebook cells remain unchanged. Locked packages do not pin remote datasets, model weights, a driver or a GPU.

GPU training, full dataset collection, hosted generation, live experiment tracking and publication were not run during review. Their current behavior and the original training numbers require separate verification. The revised code may yield different results. Original design documents describe intentions and earlier interfaces. Current module READMEs describe the reviewed scripts.
