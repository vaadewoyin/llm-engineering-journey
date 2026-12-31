"""Metrics for causal language models and reproducible validation splits."""

import math
import random
import re

import torch


def validation_indices(paper_ids, target, seed):
    """Hold out whole papers up to the nearest group boundary at or above target."""
    if not 0 < target < len(paper_ids):
        raise ValueError("Expected a positive target smaller than the dataset")
    groups = {}
    for i, paper in enumerate(paper_ids):
        if not isinstance(paper, str) or not paper.strip():
            raise ValueError("Missing paper ID")
        key = re.sub(r"v[0-9]+$", "", paper.strip())
        groups.setdefault(key, []).append(i)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    val = []
    for key in order:
        val.extend(groups[key])
        if len(val) >= target:
            break
    if len(val) == len(paper_ids):
        raise ValueError("Insufficient independent training papers")
    held = set(val)
    return [i for i in range(len(paper_ids)) if i not in held], sorted(val)


def split_dataset(dataset, config):
    target = config["data_eval_size"]
    seed = config["experiment_seed"]
    if "paper_id" not in dataset.column_names:
        print("Legacy row split. Paper leakage cannot be ruled out.")
        return dataset.train_test_split(test_size=target, seed=seed)
    train, val = validation_indices(dataset["paper_id"], target, seed)
    print(f"Grouped split: {len(train)} train and {len(val)} validation pairs")
    return {"train": dataset.select(train), "test": dataset.select(val)}


@torch.inference_mode()
def compute_perplexity(model, tokenizer, eval_dataset, max_length=2048):
    """Full rendered chat. Each predicted token contributes once, excluding the first."""
    total_nll = 0.0
    tokens = 0
    training = model.training
    model.eval()
    try:
        for row in eval_dataset:
            inputs = tokenizer(
                row["text"],
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
                padding=False,
            ).to(model.device)
            ids = inputs["input_ids"]
            count = ids.size(1) - 1
            if count <= 0:
                continue
            loss = model(**inputs, labels=ids, use_cache=False).loss.item()
            if not math.isfinite(loss):
                raise ValueError("Non-finite validation loss")
            total_nll += count * loss
            tokens += count
    finally:
        model.train(training)
    if not tokens:
        raise ValueError("No predictable validation tokens")
    return math.exp(total_nll / tokens)
