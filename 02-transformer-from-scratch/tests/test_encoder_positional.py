import torch
from transformer.encoder import TransformerEncoder
from transformer.positional import PositionalEncoding


def test_encoder_block_output(input_data):
    """Tests that encoder block output matches input shape"""
    x, _, mask = input_data
    batch_size, seq_len, emb_dim = x.shape
    num_heads = 2
    mask = mask.clone()
    mask[:, -1] = False
    transformer_encoder = TransformerEncoder(
        emb_dim=emb_dim,
        num_heads=num_heads,
        dropout=0.2,
        ffn_hidden_dim=10,
        num_layers=3,
    )
    outputs = transformer_encoder(x, key_padding_mask=mask)

    assert outputs.shape == x.shape
    assert not torch.isnan(outputs).any()


def test_positional_encoding_diffrent_position(input_data):
    """Tests that different positonal vectors are different"""
    x, _, _ = input_data  # x shape -> (2, 5, 12)
    positional_encoding = PositionalEncoding(context_len=5, emb_dim=12)
    pos_encoded_input = positional_encoding(x)
    assert not torch.allclose(
        pos_encoded_input[:, 0, :], pos_encoded_input[:, 1, :], atol=1e-6
    )


def test_validation_ignores_padding_and_weights_examples():
    from transformer.train import evaluate
    from torchmetrics import Accuracy

    class Identity(torch.nn.Module):
        def forward(self, x, key_padding_mask):
            assert key_padding_mask[:, 1].all()
            assert not key_padding_mask[:, 0].any()
            return x

    x = torch.tensor([[3.0, 0.0], [2.0, 0.0], [0.0, 4.0]])
    y = torch.zeros(3, dtype=torch.long)
    batches = [
        dict(input_ids=a, label=b, attention_mask=torch.tensor([[1, 0]] * len(a)))
        for a, b in zip(x.split(2), y.split(2))
    ]
    loss, _ = evaluate(
        Identity(), batches, Accuracy(task="multiclass", num_classes=2), "cpu"
    )
    torch.testing.assert_close(
        torch.tensor(loss), torch.nn.functional.cross_entropy(x, y)
    )
