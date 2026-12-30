import json
from src.generator import generate_pairs, process_generated_response


def test_resume_skips_only_complete_papers(tmp_path):
    papers = [{"id": key, "abstract": key} for key in ("a", "b")]
    valid = json.dumps(
        [
            {"role": "user", "content": "Why ] now?"},
            {"role": "assistant", "content": "Because."},
        ]
        * 2
    )
    path = tmp_path / "run/pairs.jsonl"
    assert generate_pairs(papers, path, lambda key: "[]" if key == "a" else valid) == 1
    calls = []
    assert generate_pairs(papers, path, lambda key: calls.append(key) or valid) == 0
    assert calls == ["a"]
    assert [json.loads(line)["paper_id"] for line in path.read_text().splitlines()] == [
        "a",
        "a",
        "b",
        "b",
    ]


def test_malformed_chat():
    for bad in ("[]", "invalid", "[{}, {}, {}, {}]"):
        assert process_generated_response(bad) == (None, None)
