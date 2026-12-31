# LLM Engineering Journey

Seven experiments in model training, inference and evaluation. I started with a multilayer perceptron, built a transformer encoder in PyTorch, then studied how data quality and compute limits affect fine-tuning.

The series concludes with [Module 07 · Fine-tuning efficiency](07-efficient-finetuning-analysis/). I’m applying what I learned in [Concrete Evidence Engine](https://github.com/vaadewoyin/concrete-evidence-engine).

## Three results worth inspecting

| Question | What the runs showed | Evidence |
|---|---|---|
| How much memory did LoRA save? | Peak allocation fell from 8.83 to 3.83 GiB on two Qwen3-1.7B runs. The LoRA run took 5.4 minutes longer. | [Measurements and limitations](07-efficient-finetuning-analysis/) |
| Did increasing rank help? | Ranks 16 and 32 both reached 6.17 reported perplexity. Rank 16 used 0.54 GiB less memory. | [Four-rank comparison](06-lora-rank-analysis/) |
| Did fine-tuning produce grounded answers? | Across ten questions at two learning rates, every answer received the lowest grounding score. | [Item-level scores](05-sft-experiment/scoring.md) |

These are historical observations. The [engineering review](REVIEW.md) separates measured results from later code corrections, including a change to how perplexity is calculated.

## Project index

| Module | Implementation | Inspect |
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

## Archive notes

The original design notes, notebooks and historical scores remain available for context. Codex assisted with the closing audit, implementation fixes, tests and documentation. The [license](LICENSE) covers the project code. Paper excerpts and third-party models retain their own terms.
