"""Bound the tests to local code. No model downloads or network required."""

from types import SimpleNamespace
from unittest.mock import Mock

import torch
from typer.testing import CliRunner
from llm_cli import cli
from llm_cli.config import GenConfig
from llm_cli.generate import GenerationEngine

runner = CliRunner()


def test_generate_config_controls_streaming(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text('{"streamer": false}')
    fake = Mock()
    fake.return_value.generate.return_value = {
        "tokenizer": SimpleNamespace(decode=lambda *a, **k: "Paris"),
        "outputs": torch.tensor([1]),
    }
    monkeypatch.setattr(cli, "GenerationEngine", fake)
    result = runner.invoke(cli.app, ["generate", "--config-file", str(path)])
    assert result.exit_code == 0, result.output
    assert "Outputs: Paris" in result.output
    assert fake.call_args.args[0].streamer is False


def test_model_error(monkeypatch):
    monkeypatch.setattr(
        cli, "GenerationEngine", Mock(side_effect=RuntimeError("offline"))
    )
    result = runner.invoke(cli.app, ["generate", "--model-id", "missing"])
    assert result.exit_code == 1
    assert "offline" in result.output


def test_help():
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "generate" in result.output and "compare" in result.output


def test_only_new_tokens_counted():
    engine = object.__new__(GenerationEngine)
    engine.device = "cpu"
    engine.config = GenConfig(streamer=False, do_sample=False)
    engine.tokenizer = Mock()
    engine.tokenizer.apply_chat_template.return_value = {
        "input_ids": torch.tensor([[1, 2]]),
        "attention_mask": torch.ones(1, 2),
    }
    engine.model = Mock()
    engine.model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
    result = engine.generate("hello")
    assert result["outputs"].tolist() == [3, 4]
    assert engine.tokenizer.apply_chat_template.call_args.kwargs["return_dict"]
    assert "temperature" not in engine.model.generate.call_args.kwargs
