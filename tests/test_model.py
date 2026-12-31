# Unit tests for src/model.py, using small dimensions on CPU.

import torch

from src.model import CLM

INPUT_DIM, HIDDEN_DIM, OUTPUT_DIM = 32, 16, 8
BATCH_SIZE, NUM_NEGATIVES = 5, 3


def make_model():
    torch.manual_seed(0)
    return CLM(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, output_dim=OUTPUT_DIM)


def test_projection_output_dimensions():
    model = make_model()
    states = torch.randn(BATCH_SIZE, INPUT_DIM)
    hard_negatives = torch.randn(BATCH_SIZE, NUM_NEGATIVES, INPUT_DIM)

    assert model.encode_states(states).shape == (BATCH_SIZE, OUTPUT_DIM)
    assert model.encode_actions(states).shape == (BATCH_SIZE, OUTPUT_DIM)
    # Hard negatives keep their [B, K] layout.
    assert model.encode_actions(hard_negatives).shape == (BATCH_SIZE, NUM_NEGATIVES, OUTPUT_DIM)


def test_projections_are_l2_normalized():
    model = make_model()
    projected = model.encode_states(torch.randn(BATCH_SIZE, INPUT_DIM) * 10)
    norms = projected.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_similarity_matrix_dimensions_and_scale():
    model = make_model()
    similarity = model(torch.randn(BATCH_SIZE, INPUT_DIM), torch.randn(BATCH_SIZE, INPUT_DIM))
    assert similarity.shape == (BATCH_SIZE, BATCH_SIZE)

    # Scale starts at 1 / 0.07 and is capped at 100.
    assert torch.isclose(model.similarity_scale(), torch.tensor(1 / 0.07), rtol=1e-5)
    with torch.no_grad():
        model.logit_scale.fill_(10.0)  # exp(10) >> 100
    assert torch.isclose(model.similarity_scale(), torch.tensor(100.0))
    # Cosine similarities times the scale never exceed the scale.
    assert model(torch.randn(BATCH_SIZE, INPUT_DIM), torch.randn(BATCH_SIZE, INPUT_DIM)).abs().max() <= 100.0 + 1e-3


def test_state_and_action_heads_have_separate_parameters():
    model = make_model()
    state_pointers = {p.data_ptr() for p in model.state_head.parameters()}
    action_pointers = {p.data_ptr() for p in model.action_head.parameters()}
    assert state_pointers.isdisjoint(action_pointers)

    # Changing one head must not change the other.
    action_before = [p.clone() for p in model.action_head.parameters()]
    with torch.no_grad():
        for parameter in model.state_head.parameters():
            parameter.add_(1.0)
    for before, after in zip(action_before, model.action_head.parameters()):
        assert torch.equal(before, after)


def test_gradients_reach_both_heads():
    model = make_model()
    similarity = model(torch.randn(BATCH_SIZE, INPUT_DIM), torch.randn(BATCH_SIZE, INPUT_DIM))
    # Any scalar that depends on all scores works for a gradient check.
    (similarity.diagonal().sum() - similarity.logsumexp(dim=1).sum()).backward()

    for head in (model.state_head, model.action_head):
        gradients = [p.grad for p in head.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in gradients)
        assert any(g.abs().sum() > 0 for g in gradients)
    assert model.logit_scale.grad is not None
