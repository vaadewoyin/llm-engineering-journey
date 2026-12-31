# 07 · Memory and validation loss across three Qwen runs

On a Modal L4, the 1.7B rank-16 LoRA run used **5.00 GiB less peak allocated memory** than the 1.7B baseline. It took **5.4 minutes longer**. Their reported validation losses differed by 0.0019.

## Historical measurements

| Metric | [Baseline](run_full_finetune.py) | [LoRA](run_lora.py) | [4-bit QLoRA](run_qlora.py) |
|---|---:|---:|---:|
| Qwen3 parameters | 1.7B | 1.7B | 8B |
| Learning rate in scripts | 0.00002 | 0.0001 | 0.0001 |
| Peak allocated memory, GiB | 8.83 | 3.83 | 7.84 |
| Peak reserved memory, GiB | 8.91 | 3.93 | 8.02 |
| Training minutes | 20.1 | 25.5 | 39.1 |
| Reported training loss | 1.4361 | 1.4730 | 1.2755 |
| Last logged validation loss | 1.4039 | 1.4020 | 1.3236 |
| Adapter size, MiB | — | 66.5 | 166.6 |

The historical “full FT” script used no adapter. The original report recorded 1.41B trainable parameters, about 82% of the model. The archive therefore calls it the non-adapter baseline. The memory counters use powers of 1024. The timer covers training, excluding initial model loading.

### What the numbers support

The two 1.7B runs show a 56.6% reduction in observed allocated memory. They used different learning rates. With one run each, the loss difference cannot establish equivalence. QLoRA had the lowest observed loss, but its base model was larger and quantized. This comparison cannot isolate a method effect or establish factual answer quality.

## Data and verification

The original run notes list 2,070 training pairs and 468 validation pairs from the [Hub dataset](https://huggingface.co/datasets/vaadewoyin/llm-engineering-journey-data). The [repository snapshot](../concrete-papers-data-pipeline/) contains **2,069 and 468**. The exact training revision is unknown. Keep this discrepancy visible when comparing results.

## Run separately on a compatible CUDA machine

From this directory with access to the model and dataset, choose a script. Each command after setup starts a separate training run.

```bash
uv sync --locked
uv run python run_full_finetune.py
uv run python run_lora.py
uv run python run_qlora.py
```

The scripts use BF16, three epochs, a 512-token limit and seed 42. They read the seed from [shared settings](../shared/configs/baseline_eval_config.json). The older hardware notes in that file describe a planning assumption. Long examples can be truncated. The scripts check the loaded splits, write model or adapter files under `outputs/` and save a local metrics.json per run. COMET_API_KEY enables external tracking.

[Original design](DESIGN.md) · [Retrospective](POSTMORTEM.md) · [Review scope](../REVIEW.md)

The original disclosure described hand-written training logic with AI assistance on syntax, logging, debugging and documentation. The later Codex review also changed implementation and test code.
