# 05 · Does a higher learning rate improve the answers?

I compared two rates for supervised fine-tuning of Qwen2.5-1.5B Instruct with rank-16 LoRA on a 4-bit base. The historical experiment used 951 synthetic arXiv QA pairs, reserving 50 pairs for validation.

| Learning rate | Reported final validation loss | Legacy perplexity | Manual mean out of 16 |
|---|---:|---:|---:|
| 0.0001 | ~1.72 | ~5.54 | 6.4 |
| 0.0003 | ~1.80 | ~5.55 | 6.3 |

The [score sheet](scoring.md) covers the same ten example IDs at each rate. Both sets scored 1/4 for factual correctness and grounding on every example. The 0.1-point gap amounts to one total rubric point across ten answers. This tiny sample gives little reason to favor either learning rate on answer quality.

## How to interpret the scores

The old scoring path removed the prompt by character count after decoding with special tokens removed. That can discard part of an answer. The printed scores remain historical because the original generations were unavailable for rescoring. The current script slices by input token count. It uses [token-weighted perplexity](../shared/src/shared/evaluation.py), whereas historical perplexities exponentiated the unweighted mean of per-example losses. Both include the prompt.

New datasets with paper IDs use grouped validation. Without those IDs the loader warns and reproduces a row split. Related questions may straddle that split. Validation is used for checkpoint selection.

## Run one experiment at a time

From this directory on a CUDA machine with model and dataset access, choose one rate per process.

```bash
uv sync --locked
uv run python scripts/main.py --lr 1e-4
uv run python scripts/main.py --lr 3e-4
```

Each rate has a separate output directory. The script reads the [configuration](configs/baseline_eval_config.json) and uses Comet when COMET_API_KEY is set. The [environment probe](tests/test_env.py) separately needs credentials, downloads a model and contacts Comet.

[Rubric](eval/qualitative_rubric.md) · [Original design](DESIGN.md) · [Retrospective](POSTMORTEM.md)
