import math
from types import SimpleNamespace

import pytest
import torch

from shared.evaluation import compute_perplexity, validation_indices


class Inputs(dict):
    def to(self, device):
        return self


class Model(torch.nn.Module):
    device = "cpu"

    def forward(self, input_ids, labels, use_cache):
        assert not self.training
        assert torch.equal(input_ids, labels)
        return SimpleNamespace(loss=torch.tensor(math.log(input_ids.size(1))))


def tokenize(text, **options):
    assert options["add_special_tokens"] is False
    return Inputs(input_ids=torch.arange(len(text)).unsqueeze(0))


def test_perplexity_weights_predicted_tokens_and_restores_mode():
    model = Model()
    value = compute_perplexity(model, tokenize, [{"text": "ab"}, {"text": "abcd"}])
    assert value == pytest.approx((2 * 4**3) ** 0.25)
    assert model.training
    with pytest.raises(ValueError, match="No predictable"):
        compute_perplexity(model, tokenize, [{"text": "a"}])


def test_paper_versions_stay_together():
    keys = ["123v1", "999v1", "123v2", "999v3"]
    train, val = validation_indices(keys, 1, 45)
    assert set(train) in ({0, 2}, {1, 3})
    assert sorted(train + val) == list(range(4))
    assert (train, val) == validation_indices(keys, 1, 45)
    with pytest.raises(ValueError):
        validation_indices(["123v1", "123v2"], 1, 45)


def test_missing_metrics_are_never_reported_as_zero(tmp_path):
    from shared.reporting import training_metrics

    state = SimpleNamespace(log_history=[], best_metric=None)
    metrics = training_metrics(
        SimpleNamespace(state=state),
        SimpleNamespace(metrics={"train_loss": 0.0}),
        {},
        tmp_path,
        {},
    )
    assert metrics == {"train_loss": 0.0}


def test_hub_split_checks():
    from shared.data import validate_splits

    row = dict(question="How much?", answer="10", paper_id="a")
    validate_splits([row], [dict(row, question="Why?", paper_id="b")])
    for bad in (
        dict(row, question="other"),
        dict(row, question="HOW  MUCH?", paper_id="b"),
    ):
        with pytest.raises(ValueError, match="overlap"):
            validate_splits([row], [bad])
