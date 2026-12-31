"""Write local training summaries even when external tracking is disabled."""

import json
from pathlib import Path


def training_metrics(trainer, result, peaks, output_dir, parameters):
    evaluations = [
        r["eval_loss"] for r in trainer.state.log_history if "eval_loss" in r
    ]
    metrics = {
        **peaks,
        **parameters,
        "train_loss": result.metrics.get("train_loss"),
        "last_logged_eval_loss": evaluations[-1] if evaluations else None,
        "best_eval_loss": trainer.state.best_metric,
        "train_runtime_sec": result.metrics.get("train_runtime"),
    }
    adapter = Path(output_dir) / "final" / "adapter_model.safetensors"
    if adapter.exists():
        metrics["adapter_size_mib"] = adapter.stat().st_size / 1024**2
    summary = json.dumps(metrics, indent=2, allow_nan=False)
    (Path(output_dir) / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return {key: value for key, value in metrics.items() if value is not None}
