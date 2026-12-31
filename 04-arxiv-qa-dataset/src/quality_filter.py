"""Filter generated ChatML pairs into outputs/final/qa_pairs.jsonl."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE_PATH = PROJECT_ROOT / "configs" / "pipeline_config.json"
QA_PAIRS_PATH = PROJECT_ROOT / "outputs" / "pairs" / "pairs.jsonl"
FILTERED_PAIRS_PATH = PROJECT_ROOT / "outputs" / "final" / "qa_pairs.jsonl"


def load_config(config_path: Path) -> dict:
    with config_path.open(encoding="utf-8") as source:
        return json.load(source)


def is_valid_chatml_pair(obj: dict, config: dict) -> bool:
    """Require a user question and an assistant answer meeting the word limits."""
    if not isinstance(obj, dict):
        return False
    messages = obj.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        return False

    for message, role, limit in zip(
        messages,
        ("user", "assistant"),
        ("min_question_length", "min_answer_length"),
        strict=True,
    ):
        if not isinstance(message, dict) or message.get("role") != role:
            return False
        content = message.get("content")
        if not isinstance(content, str) or len(content.split()) < config[limit]:
            return False
    return True


def filter_pairs(source: Path, destination: Path, config: dict) -> tuple[int, int]:
    """Return counts of input lines and accepted pairs, including malformed lines in total."""
    total = passed = 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        source.open(encoding="utf-8") as records,
        destination.open("w", encoding="utf-8") as output,
    ):
        for line in records:
            total += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if is_valid_chatml_pair(record, config):
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                passed += 1
    return total, passed


def main() -> None:
    import os

    config = load_config(CONFIG_FILE_PATH)
    total, passed = filter_pairs(QA_PAIRS_PATH, FILTERED_PAIRS_PATH, config)
    print(f"Total Q&A pairs before filtering - {total}")
    print(f"Total Q&A pairs after filtering - {passed}")

    if not os.getenv("COMET_API_KEY"):
        return
    import comet_ml

    experiment = comet_ml.Experiment(project_name="week04-qa-dataset")
    try:
        experiment.log_metric("total_pairs", total)
        experiment.log_metric("passed_pairs", passed)
        if total:
            experiment.log_metric("rejection_rate", (total - passed) / total)
    finally:
        experiment.end()


if __name__ == "__main__":
    main()
