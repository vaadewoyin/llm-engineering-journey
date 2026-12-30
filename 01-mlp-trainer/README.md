# 01 · Forest cover classification

A PyTorch MLP predicts seven cover types from 54 cartographic features. The [data loader](src/mlp_trainer/data_processing.py) reserves 20% for testing and splits the remaining rows into 85% training and 15% validation. It stratifies by class and fits the scaler on training rows only.

## Historical results

| Hidden layers | Scheduler | Reported test accuracy |
|---|---|---:|
| 128 | None | 82.0% |
| 128, 96 | None | 91.9% |
| 128, 96 | ReduceLROnPlateau | 94.2% |

These runs differ by 12.2 percentage points from first to last. The table compares multiple configurations on the test set. Treat it as exploratory. The original report lacks per-run seeds and saved predictions, and the early trainer accumulated validation accuracy across epochs. The revised trainer resets that metric, weights losses by example count and prints percentages correctly. No historical score was recalculated.

## Run from this directory

```bash
uv sync --locked
uv run mlp-trainer --epochs 20 --hidden-dim 128 --hidden-dim 96 --use-scheduler --seed 45
uv run python -m pytest -q tests
```

The first training run downloads CoverType. The command illustrates the two-layer architecture. Exact recovery of the reported scores is unverified. The [tests](tests/test_trainer.py) use synthetic data and check parameter updates, metric isolation, uneven batches and initialization. The [notebooks](notebooks/) preserve earlier explorations.
