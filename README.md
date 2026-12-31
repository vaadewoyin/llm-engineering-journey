# LLM Engineering Journey

I started this project to understand how language models work and what it takes to train and evaluate them.

I worked through seven modules, from training a simple neural network in PyTorch to comparing fine-tuning methods on Qwen models. The series ends with [Module 07](07-efficient-finetuning-analysis/).

## What I learnt

The result that stood out to me was how poorly the fine-tuned models answered questions. I scored the same ten questions at two learning rates. Every answer scored 1 out of 4 for groundedness. [These are the scores](05-sft-experiment/scoring.md).

I also compared memory use and training time.

- [LoRA rank](06-lora-rank-analysis/) — Ranks 16 and 32 both gave a perplexity of 6.17 to two decimal places. Rank 16 used 0.54 GiB less GPU memory.
- [Fine-tuning efficiency](07-efficient-finetuning-analysis/) — On Qwen3-1.7B, the LoRA run used 3.83 GiB of peak allocated memory compared with 8.83 GiB for the baseline. It took 5.4 minutes longer.

I’m taking what I learnt about evaluating answers into [Concrete Evidence Engine](https://github.com/vaadewoyin/concrete-evidence-engine).

## Modules

| Module | Focus | Code and notes |
|---|---|---|
| [01 · Forest cover classification](01-mlp-trainer/) | MLP training, validation and learning-rate scheduling | [Training tests](01-mlp-trainer/tests/test_trainer.py) |
| [02 · Transformer from scratch](02-transformer-from-scratch/) | Multi-head attention, padding masks and AG News classification | [PyTorch reference comparison](02-transformer-from-scratch/tests/test_attention.py) |
| [03 · Inference CLI](03-llm-inference-cli/) | Streaming, greedy decoding and generation timing | [Local model test](03-llm-inference-cli/tests/test_local_model.py) |
| [04 · arXiv dataset](04-arxiv-qa-dataset/) | Synthetic QA generation, restart handling and filtering | [Generator](04-arxiv-qa-dataset/src/generator.py) |
| [05 · Supervised fine-tuning](05-sft-experiment/) | Learning-rate comparison on Qwen2.5-1.5B | [Scoring rubric](05-sft-experiment/eval/qualitative_rubric.md) |
| [06 · LoRA rank](06-lora-rank-analysis/) | Memory, runtime and validation loss across four ranks | [Sweep script](06-lora-rank-analysis/scripts/main.py) |
| [07 · Fine-tuning efficiency](07-efficient-finetuning-analysis/) | Baseline, LoRA and QLoRA on a Modal L4 | [Retrospective](07-efficient-finetuning-analysis/POSTMORTEM.md) |

The [concrete data pipeline](concrete-papers-data-pipeline/) includes 2,537 QA pairs from 277 paper IDs and a [manual review of 20 cases](concrete-papers-data-pipeline/spot_check_audit.md). The [shared package](shared/) contains the evaluation and reporting code.

## Verification

For a quick check, run this from the repository root with Python 3.12. It reads both committed split files using only the standard library.

```bash
python concrete-papers-data-pipeline/src/verify_no_leakage.py
```

For the complete CPU checks, use [uv](https://docs.astral.sh/uv/) on Linux with Python 3.12. Installation needs network access. The tests use local inputs and a randomly initialized miniature language model.

```bash
uv venv --python 3.12 .venv
uv pip install torch==2.16.0+cpu --index https://download.pytorch.org/whl/cpu --default-index https://pypi.org/simple
uv pip install -r requirements-test.txt
.venv/bin/python scripts/check.py
```

The [check script](scripts/check.py) runs projects in separate processes. GPU training, external APIs and private datasets are outside the CPU suite. See each module for its own locked environment and prerequisites.

[Evaluation notes and limitations](REVIEW.md) · [License](LICENSE)

The license covers the project code. Paper excerpts and third-party models retain their own terms.
