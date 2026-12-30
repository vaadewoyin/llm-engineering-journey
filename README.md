# LLM Engineering Journey

I use this repository to study how language models work, train them on small datasets and measure what changes across experiments.

## Where to start

- [Transformer from scratch](02-transformer-from-scratch/) implements attention, positional encoding and an encoder in PyTorch. Start with the [attention tests](02-transformer-from-scratch/tests/test_attention.py).
- [Efficient fine-tuning](07-efficient-finetuning-analysis/) reports peak allocated GPU memory of **8.83 GB** for the full fine-tuning run and **3.83 GB** for LoRA on Qwen3-1.7B. Both ran on a Modal L4. The QLoRA run used an 8B model, so that comparison also changes model size.
- [Concrete papers pipeline](concrete-papers-data-pipeline/) prepares research data and [splits by paper](concrete-papers-data-pipeline/src/make_splits.py) to keep examples from the same paper together.

## Projects

| Module | Focus |
|---|---|
| [01 · MLP trainer](01-mlp-trainer/) | Train a classifier on CoverType with a reproducible split and a command-line interface. |
| [02 · Transformer from scratch](02-transformer-from-scratch/) | Build and test the components of a sequence classifier. |
| [03 · Inference CLI](03-llm-inference-cli/) | Configure generation, stream responses and compare models. |
| [04 · arXiv QA dataset](04-arxiv-qa-dataset/) | Clean abstracts, generate question–answer pairs and filter records. |
| [05 · Supervised fine-tuning](05-sft-experiment/) | Compare two learning rates for Qwen2.5-1.5B using perplexity and qualitative scoring. |
| [06 · LoRA rank analysis](06-lora-rank-analysis/) | Compare ranks 8, 16, 32 and 64 on a filtered dataset. |
| [07 · Efficient fine-tuning](07-efficient-finetuning-analysis/) | Compare memory, runtime and evaluation loss across training runs. |

[Shared utilities](shared/) cover configuration, data loading, paths and memory tracking.

## Run a small check

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/) to run the dataset tests without downloading models, configuring tracking or using a GPU.

```bash
cd 04-arxiv-qa-dataset
uv run --no-project --with pytest python -m pytest -q tests
```

Each project has its own environment. See the individual READMEs for full experiments and hardware requirements.

## Next steps

Folders 08–14 are placeholders for alignment, retrieval, evaluation, serving, agents, deployment and portfolio work. My applied retrieval project lives in [Concrete Evidence Engine](https://github.com/vaadewoyin/concrete-evidence-engine).
