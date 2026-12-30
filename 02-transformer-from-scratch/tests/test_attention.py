import torch
from transformer.attention import MultiHeadAttention


def test_multihead_attention(input_data):
    """Test that MultiHeadAttention has same shape as input"""
    x, _, mask = input_data
    batch_size, seq_len, emb_dim = x.shape
    num_heads = 2
    attn = MultiHeadAttention(emb_dim=emb_dim, num_heads=num_heads, dropout=0.0)
    outputs, weights = attn(x, x, x, key_padding_mask=mask)

    assert outputs.shape == (batch_size, seq_len, emb_dim)
    assert weights.shape == (batch_size, num_heads, seq_len, seq_len)


def test_padding_mask_weights(input_data):
    """Tests that attention weight at mask positions are zero."""
    x, _, mask = input_data
    batch_size, seq_len, emb_dim = x.shape
    num_heads = 2
    attn = MultiHeadAttention(emb_dim=emb_dim, num_heads=num_heads, dropout=0.0)
    _, weights = attn(x, x, x, key_padding_mask=mask)

    rows, cols = torch.where(mask)  # row(batch) & col(idx_pos) where mask is trur
    for batch, mask_true_pos in zip(rows, cols):
        # Check that attention weights for the padding cols are zero
        assert torch.allclose(
            input=weights[batch, :, :, [mask_true_pos]],
            other=torch.tensor(0.0),
            atol=1e-8,
        )

    print("Padding mask test passed.")


def test_fully_masked_query_has_zero_output_and_finite_gradient():
    layer = MultiHeadAttention(8, 2, 0.0)
    x = torch.randn(2, 3, 8, requires_grad=True)
    mask = torch.tensor([[True, True, True], [False, False, True]])
    y, w = layer(x, x, x, key_padding_mask=mask)
    assert torch.count_nonzero(y[0]) == torch.count_nonzero(w[0]) == 0
    torch.testing.assert_close(w[1].sum(-1), torch.ones(2, 3))
    y.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_causal_attention_matches_torch_reference():
    layer = MultiHeadAttention(8, 2, 0.0)
    ref = torch.nn.MultiheadAttention(8, 2, batch_first=True)
    with torch.no_grad():
        projections = (layer.wq, layer.wk, layer.wv)
        ref.in_proj_weight.copy_(torch.cat([p.weight for p in projections]))
        ref.in_proj_bias.copy_(torch.cat([p.bias for p in projections]))
        ref.out_proj.load_state_dict(layer.proj.state_dict())
    x = torch.randn(3, 4, 8)
    mask = torch.ones(4, 4, dtype=torch.bool).triu(1)
    actual = layer(x, x, x, attn_mask=mask)
    expected = ref(x, x, x, attn_mask=mask, average_attn_weights=False)
    torch.testing.assert_close(actual, expected)
