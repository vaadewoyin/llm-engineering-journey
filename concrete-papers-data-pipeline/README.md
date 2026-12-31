# Concrete research QA pipeline

This pipeline prepared data for [the Qwen comparison](../07-efficient-finetuning-analysis/). It finds papers, extracts selected sections, generates candidate questions, applies a model judge and assigns whole papers to one split.

## Inspect the committed snapshot

From this directory, run the standard-library check without downloading PDFs or loading a model.

```bash
python src/verify_no_leakage.py
```

| Split | Paper IDs | QA pairs |
|---|---:|---:|
| Training | 222 | 2,069 |
| Validation | 55 | 468 |

The [verifier](src/verify_no_leakage.py) checks nonempty fields and splits, unique global IDs and exact cross-split matches after case and whitespace normalization on paper IDs, titles, questions, global IDs and source text. It cannot detect every near-duplicate article or paraphrase. The snapshot has no independent test set.

The [20-case manual review](spot_check_audit.md) includes selected failures and borderline cases. For example, case 7 shows how a generic answer can pass the model judge while missing the engineering significance requested. The sample mixes selection methods, so its disagreement rate would be a poor estimate of overall quality.

## Rebuilding the pipeline

Use a separate checkout for regeneration. The final split writer replaces files under `data/splits`. The checked-in snapshot is preserved for inspection.

| Stage | Entry point | Requirements |
|---|---|---|
| Collect and chunk | [paper_chunker.py](src/paper_chunker.py) | Semantic Scholar, HTTPS PDF sources, Docling and tiktoken. S2_API_KEY supplies API access. |
| Generate | [qa_generate.py](src/qa_generate.py) | vLLM, the configured Qwen model, GPU and tracking access |
| Judge | [qa_judge.py](src/qa_judge.py) | vLLM, the configured Gemma model, GPU and tracking access |
| Keep and deduplicate | [clean_qa_pairs.py](src/clean_qa_pairs.py) | Generated pairs and verdicts from the same run |
| Partition | [make_splits.py](src/make_splits.py) | Cleaned pairs with paper IDs |
| Verify | [verify_no_leakage.py](src/verify_no_leakage.py) | Both JSONL split files |

Run scripts in table order with `uv run --locked python src/<filename>`. Inspect [configuration](src/config.py) and [prompts](src/prompts.py) first. Confirm model access, GPU capacity and tracking workspace before launching generation or judging. These scripts use HF_TOKEN for gated access and COMET_API_KEY for Opik. Batch tracing suppresses input and output capture.

The collector filters for source metadata marked CCBY. Check the original paper and attribution requirements before reuse. The code license does not grant rights to paper excerpts. Paragraphs exceeding the token target stay intact. A failed batch stops the run and can leave partial files. Regenerate that stage before continuing.
