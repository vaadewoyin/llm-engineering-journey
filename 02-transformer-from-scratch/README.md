# 02 · Transformer encoder from scratch

A four-layer encoder classifies AG News articles into World, Sports, Business or Sci/Tech. It uses the BERT uncased tokenizer, learned token and position embeddings, four attention heads, a hidden width of 128 and a classifier on the first token. The encoder weights start from scratch.

## How to inspect the implementation

Start with [attention](src/transformer/attention.py), then follow [residuals and normalization](src/transformer/encoder.py) into the [classifier](src/transformer/classifier.py). Boolean masks use true for positions to ignore. A fully masked query produces zero attention output. [Tests](tests/test_attention.py) compare outputs and per-head weights against PyTorch with the same projections and check finite gradients on masked rows.

## Historical results

The original report gives **90.6% test accuracy** for the full classifier. The ablations below use validation accuracy after 15 epochs.

| Variant | Validation accuracy | Difference from full model |
|---|---:|---:|
| Full encoder | 91.7% | — |
| No learned positions | 90.4% | −1.3 points |
| One head | 91.5% | −0.2 points |
| No layer normalization | 89.6% | −2.1 points |

Removing layer normalization had the largest observed difference. The archive lacks repeated runs and individual ablation scripts. The small head-count difference alone gives little basis for choosing an architecture.

## Run from this directory

```bash
uv sync --locked
uv run python -m pytest -q tests
uv run python -m transformer.train
```

Training downloads the tokenizer and AG News. The loader splits 15% of the training portion into validation with seed 42. Model initialization uses seed 45. See [training](src/transformer/train.py) for the 15-epoch AdamW configuration.
