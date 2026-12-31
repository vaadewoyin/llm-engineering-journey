import pytest
from config import SplitConfig
from clean_qa_pairs import keep_keys, filter_generated
from verify_no_leakage import verify, run_pipeline
from make_splits import split_papers
from paragraphs import pack_paragraphs


def test_snapshot():
    run_pipeline()


def test_overlap_detected_even_when_ids_differ():
    row = dict(paper_id="a", global_id="1", text="x", question="W h", paper_title="A")
    other = dict(
        paper_id="b", global_id="2", text="y", question="w  H", paper_title="B"
    )
    with pytest.raises(ValueError, match="question"):
        verify([row], [other])


def test_split_is_grouped_and_stable():
    groups = {str(i): [i, i] for i in range(10)}
    train, val = split_papers(groups, SplitConfig())
    assert not set(train) & set(val)
    assert len(train) + len(val) == 20
    assert (train, val) == split_papers(dict(reversed(groups.items())), SplitConfig())


def test_oversize_paragraphs_preserve_order():
    assert pack_paragraphs("aa\n\n123456\n\nb\n\nc", str, 4) == [
        "aa",
        "123456",
        "b\n\nc",
    ]


def test_judgment_cannot_transfer_to_different_answer():
    cfg = SplitConfig()
    pair = dict(paper_id="p", global_id="g", question="Why?", answer="Because")
    keys = keep_keys([dict(pair, decision="keep")], cfg)
    kept, missing, _ = filter_generated([dict(pair, answer="Other"), pair], keys, cfg)
    assert kept == [pair] and missing == 1
