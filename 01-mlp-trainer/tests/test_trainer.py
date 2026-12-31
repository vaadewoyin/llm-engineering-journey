import pytest
import torch
from torchmetrics import Accuracy
from mlp_trainer.trainer import evaluate, train_one_epoch


def test_sample_weighting_and_metric_isolation():
    model = torch.nn.Identity()
    metric = Accuracy(task="multiclass", num_classes=2)
    x = torch.tensor([[3.0, 0.0], [2.0, 0.0], [0.0, 4.0]])
    y = torch.zeros(3, dtype=torch.long)
    loss, acc = evaluate(model, [(x[:2], y[:2]), (x[2:], y[2:])], metric, "cpu")
    assert loss == pytest.approx(torch.nn.functional.cross_entropy(x, y).item())
    assert acc == pytest.approx(2 / 3)
    assert evaluate(model, [(x[2:], y[2:])], metric, "cpu")[1] == 0
    with pytest.raises(ValueError, match="Empty"):
        evaluate(model, [], metric, "cpu")


def test_training_updates_parameters():
    model = torch.nn.Linear(2, 2)
    x = torch.eye(2)
    y = torch.tensor([0, 1])
    before = model.weight.detach().clone()
    train_one_epoch(
        model,
        [(x, y)],
        torch.optim.SGD(model.parameters(), lr=0.1),
        Accuracy(task="multiclass", num_classes=2),
        "cpu",
    )
    assert not torch.equal(before, model.weight)


def test_cli_uses_seed_and_device(monkeypatch):
    from typer.testing import CliRunner
    from mlp_trainer import cli

    captured = []

    def intercept(*args, **kwargs):
        assert next(args[5].parameters()).device == args[3]
        captured.append(next(args[5].parameters()).detach().clone())
        return [], [], [], []

    monkeypatch.setattr(cli, "load_and_preprocess_data", lambda *args: (None,) * 3)
    monkeypatch.setattr(cli, "train_model", intercept)
    monkeypatch.setattr(cli, "save_training_curve_plot", lambda *args: None)
    for _ in range(2):
        result = CliRunner().invoke(cli.app, ["--seed", "13", "--epochs", "1"])
        assert result.exit_code == 0, result.exception
    torch.testing.assert_close(*captured)
