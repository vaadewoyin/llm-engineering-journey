# 03 · Inference CLI

Generate text or compare two chat models sequentially. The [engine](src/llm_cli/generate.py) requires a tokenizer with a chat template, removes the prompt by token count and times generation after model loading. It synchronizes CUDA at the timing boundaries.

## Run from this directory

```bash
uv sync --locked
uv run llm-cli --help
uv run llm-cli generate --prompt "Explain attention in one sentence." --no-streamer --no-do-sample
uv run llm-cli generate --config-file configs/default_config.json
uv run llm-cli compare --model-id1 HuggingFaceTB/SmolLM2-135M-Instruct --model-id2 Qwen/Qwen2-0.5B-Instruct --prompt "Explain fine-tuning."
uv run python -m pytest -q tests
```

Generation downloads model weights on first use. A [JSON configuration](configs/default_config.json) takes precedence over generation flags. The prompt stays on the command line. Comparisons use greedy decoding with streaming disabled. The [CLI tests](tests/test_cli.py) substitute local test doubles for model downloads.

## Historical single-prompt observations

| Model | New tokens | Seconds | Tokens/s |
|---|---:|---:|---:|
| SmolLM2-135M-Instruct | 56 | 7.89 | 7.10 |
| Qwen2-0.5B-Instruct | 24 | 5.70 | 4.21 |

These observations predate the timing and decoding changes. Tokenizers and output lengths differ. Without hardware metadata, warm-ups and repeat measurements, these numbers only illustrate the CLI output. See the [original design](DESIGN.md).
