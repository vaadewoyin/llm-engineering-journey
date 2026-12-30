# 06 · How much LoRA rank was useful?

Four Qwen2.5-1.5B runs used a 4-bit base, three epochs, a learning rate of 0.0002 and alpha equal to rank. The historical filtering pass retained 703 arXiv QA pairs. Validation used 50 rows.

| Rank | Best validation loss | Legacy perplexity | Peak allocated GiB | Minutes |
|---:|---:|---:|---:|---:|
| 8 | 1.8355 | 6.21 | 1.88 | 8.38 |
| 16 | 1.8085 | 6.17 | 2.42 | 8.35 |
| 32 | 1.8101 | 6.17 | 2.96 | 8.57 |
| 64 | 1.8303 | 6.30 | 3.71 | 9.27 |

**Rank 16** was a reasonable choice for these runs. It tied rank 32 at the displayed perplexity precision and used 0.54 GiB less memory. Rank 8 used the least memory. One run per rank provides no estimate of seed variability.

The original notes report 6.2/16 for ten manually reviewed rank-16 outputs. No item-level score sheet is available here. The dataset differs from [module 05](../05-sft-experiment/), so differences across modules cannot be attributed to rank alone.

## Run from this directory

```bash
uv sync --locked
uv run python scripts/main.py
```

This launches four GPU runs. It needs access to the configured Hugging Face dataset and model. COMET_API_KEY enables tracking. Each rank saves its adapter under `outputs/rank-<rank>/final`.

The [script](scripts/main.py) now matches filter words case-insensitively, so retained counts can change. It groups papers when IDs exist. Historical row splits cannot establish paper independence. Legacy perplexity averaged example losses equally. The [revised metric](../shared/src/shared/evaluation.py) weights predicted tokens across the whole chat. Keep the two series separate.

[Configuration](config/baseline_eval_config.json) · [Rubric](eval/qualitative_rubric.md) · [Design](DESIGN.md) · [Retrospective](POSTMORTEM.md)
