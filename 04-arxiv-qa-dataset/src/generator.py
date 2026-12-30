"""Generate two ChatML pairs per paper. Resume only from complete paper records."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"


def process_generated_response(response):
    """Accept a JSON array with exactly two alternating, nonempty exchanges."""
    try:
        messages = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return None, None
    if not isinstance(messages, list) or len(messages) != 4:
        return None, None
    for message, role in zip(messages, ("user", "assistant") * 2, strict=True):
        if not isinstance(message, dict) or message.get("role") != role:
            return None, None
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            return None, None
    return {"messages": messages[:2]}, {"messages": messages[2:]}


def generate_pairs(papers, destination, generate):
    """Store both pairs in one checkpoint record before rebuilding flat JSONL."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = destination.with_suffix(".checkpoint.jsonl")
    if destination.exists() and not checkpoint.exists():
        raise ValueError(
            "Move the legacy pairs file aside before starting a fresh run."
        )
    complete = {}
    if checkpoint.exists():
        with checkpoint.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                complete[row["paper_id"]] = row["pairs"]
    selected = {paper["id"]: paper["abstract"] for paper in papers}
    with checkpoint.open("a", encoding="utf-8") as log:
        for paper_id, abstract in selected.items():
            if paper_id in complete:
                continue
            pairs = process_generated_response(generate(abstract))
            if pairs[0] is None:
                continue
            log.write(json.dumps({"paper_id": paper_id, "pairs": pairs}) + "\n")
            log.flush()
            complete[paper_id] = pairs
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as out:
        for paper_id in selected:
            for pair in complete.get(paper_id, []):
                out.write(json.dumps(dict(pair, paper_id=paper_id)) + "\n")
    temporary.replace(destination)
    return len(selected.keys() - complete.keys())


def main():
    from unsloth import FastLanguageModel
    from transformers import set_seed

    set_seed(42)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/llama-3-8b-Instruct-bnb-4bit",
        max_seq_length=2048,
        dtype=None,
        load_in_4bit=True,
        device_map="auto",
    )
    prompt = (ROOT / "configs/prompt.txt").read_text(encoding="utf-8")

    def generate(abstract):
        inputs = tokenizer(f"{prompt}\n\nAbstract: {abstract}", return_tensors="pt").to(
            model.device
        )
        length = inputs["input_ids"].shape[1]
        if length >= 2048:
            return "[]"
        tokens = model.generate(
            **inputs,
            max_new_tokens=min(768, 2048 - length),
            do_sample=True,
            temperature=0.6,
            repetition_penalty=1.2,
        )
        return tokenizer.decode(tokens[0, length:], skip_special_tokens=True)

    with (OUTPUT / "cleaned/cleaned_papers.jsonl").open(encoding="utf-8") as source:
        papers = [json.loads(line) for line in source if line.strip()]
    skipped = generate_pairs(papers[:1000], OUTPUT / "pairs/pairs.jsonl", generate)
    print(f"Papers without two valid pairs: {skipped}")


if __name__ == "__main__":
    main()
