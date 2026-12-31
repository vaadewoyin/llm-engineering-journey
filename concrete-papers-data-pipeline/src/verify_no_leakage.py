"""Fail on empty splits, missing keys, duplicate IDs or exact cross-split overlap."""

import json
from config import SplitConfig


def load_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def verify(train, val):
    if not train or not val:
        raise ValueError("Empty split")
    for field in ("paper_id", "global_id", "question", "text", "paper_title"):
        groups = []
        for rows in (train, val):
            values = set()
            for row in rows:
                value = row.get(field)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Missing {field}")
                values.add(" ".join(value.casefold().split()))
            if field == "global_id" and len(values) != len(rows):
                raise ValueError("Duplicate global_id")
            groups.append(values)
        if groups[0] & groups[1]:
            raise ValueError(f"Cross-split overlap in {field}")


def run_pipeline(cfg=SplitConfig()):
    train, val = [
        load_jsonl(cfg.splits_dir / name) for name in ("train.jsonl", "val.jsonl")
    ]
    verify(train, val)
    for label, rows in (("train", train), ("validation", val)):
        print(
            f"{label}: {len(rows)} pairs, {len({r[cfg.split_by] for r in rows})} papers"
        )
    print("Passed exact overlap checks on normalized fields.")


if __name__ == "__main__":
    run_pipeline()
