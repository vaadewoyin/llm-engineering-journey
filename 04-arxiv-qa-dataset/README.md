# 04 · Synthetic questions from arXiv abstracts

The original Kaggle experiment used a 4-bit Llama 3 8B Instruct model. Of 1,044 generated pairs, 951 passed the historical filter. That is an 8.9% rejection rate. Structural checks cannot establish factual accuracy. The [manual scores in module 05](../05-sft-experiment/scoring.md) show why this distinction matters.

## Run from this directory

```bash
uv sync --locked
uv run python src/scraper.py
uv run python src/cleaner.py
uv run --extra generation python src/generator.py
uv run python src/quality_filter.py
```

The scraper uses arXiv and the [configuration](configs/pipeline_config.json) specifies a 60-second request interval. The optional generation step requires a compatible CUDA environment and access to the configured model. Use the [CPU checks](../README.md#verification) for a quick test without either service.

- The cleaner deduplicates paper IDs and accepts abstracts of 50–400 words.
- The generator processes up to the first 1,000 cleaned papers, expects two user/assistant exchanges and records both together in a checkpoint keyed by paper ID. A repeat run retries skipped papers. Move the checkpoint and output together before changing the input snapshot, model or prompt.
- The filter validates roles and text, preserves quotes and uses the configured minimums of 10 words each. Set COMET_API_KEY in the environment to log counts. Results go to `outputs/final/qa_pairs.jsonl`.
- New records include `paper_id` for grouping. Older datasets may lack it. Publishing is a separate, explicit operation through [push_to_hub.py](push_to_hub.py) with a destination supplied via `--repo`.

The [notebook](notebook/) and [design notes](DESIGN.md) preserve the earlier experiment. The revised prompt and parser may yield different acceptance counts.
