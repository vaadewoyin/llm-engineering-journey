"""Check paper identity before training and render chat with each model's tokenizer."""


def validate_splits(train, val):
    for name, rows in (("train", train), ("validation", val)):
        if not len(rows):
            raise ValueError(f"Empty {name} split")
        for row in rows:
            for key in ("paper_id", "question", "answer"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Missing {key} in {name}")
    for key in ("paper_id", "question"):
        seen = {" ".join(row[key].casefold().split()) for row in train}
        if any(" ".join(row[key].casefold().split()) in seen for row in val):
            raise ValueError(f"Cross-split overlap in {key}")


def prepare_dataset(hf_repo: str):
    from datasets import load_dataset

    train = load_dataset(hf_repo, split="train")
    val = load_dataset(hf_repo, split="validation")
    validate_splits(train, val)
    print(f"Pairs: {len(train)} training, {len(val)} validation")
    return train, val


def build_message(row):
    return [
        {"role": "user", "content": row["question"]},
        {"role": "assistant", "content": row["answer"]},
    ]


def format_chat(tokenizer, dataset):
    def build_prompt(row):
        prompt = tokenizer.apply_chat_template(
            build_message(row), tokenize=False, add_generation_prompt=False
        )
        return {"text": prompt}

    return dataset.map(build_prompt, remove_columns=dataset.column_names)
