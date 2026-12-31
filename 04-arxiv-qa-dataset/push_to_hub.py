"""Explicitly publish the filtered JSONL to a private Hugging Face dataset."""

from argparse import ArgumentParser
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Your account/dataset")
    args = parser.parse_args()
    from datasets import load_dataset

    path = Path(__file__).resolve().parent / "outputs/final/qa_pairs.jsonl"
    dataset = load_dataset("json", data_files=str(path), split="train")
    dataset.push_to_hub(args.repo, private=True)


if __name__ == "__main__":
    main()
