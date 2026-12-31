# Unit tests for src/losses.py with small hand-made logit matrices.

import torch
import torch.nn.functional as F

from src.losses import midtraining_loss, pretraining_loss

BATCH_SIZE = 4


def distinct_doc_ids():
    return torch.arange(BATCH_SIZE)


def test_matches_reference_cross_entropy():
    # With no shared documents, the loss is the mean of row-wise and
    # column-wise cross-entropy with diagonal targets.
    torch.manual_seed(0)
    similarity = torch.randn(BATCH_SIZE, BATCH_SIZE) * 5
    targets = torch.arange(BATCH_SIZE)
    expected = (F.cross_entropy(similarity, targets) + F.cross_entropy(similarity.t(), targets)) / 2
    assert torch.isclose(pretraining_loss(similarity, distinct_doc_ids()), expected, atol=1e-6)


def test_correct_predictions_give_lower_loss():
    correct = 10.0 * torch.eye(BATCH_SIZE)  # positives score highest
    wrong = 10.0 * (1 - torch.eye(BATCH_SIZE))  # negatives score highest
    assert pretraining_loss(correct, distinct_doc_ids()) < pretraining_loss(wrong, distinct_doc_ids())


def test_same_document_negatives_are_masked():
    # Pairs 0 and 1 share a document, so S[0, 1] and S[1, 0] are false
    # negatives: changing them must not change the loss.
    doc_ids = torch.tensor([7, 7, 8, 9])
    similarity = torch.randn(BATCH_SIZE, BATCH_SIZE)
    changed = similarity.clone()
    changed[0, 1] = 50.0
    changed[1, 0] = -50.0
    assert torch.isclose(pretraining_loss(similarity, doc_ids), pretraining_loss(changed, doc_ids))

    # Without the shared document, the same change does matter.
    assert not torch.isclose(pretraining_loss(similarity, distinct_doc_ids()),
                             pretraining_loss(changed, distinct_doc_ids()))


def test_padded_hard_negatives_are_ignored():
    torch.manual_seed(0)
    similarity = torch.randn(BATCH_SIZE, BATCH_SIZE)
    hard_negative_logits = torch.randn(BATCH_SIZE, 3)
    counts = torch.tensor([2, 0, 1, 3])

    # Change only padded slots (index >= count).
    changed = hard_negative_logits.clone()
    changed[0, 2] = 100.0
    changed[1, :] = 100.0
    changed[2, 1:] = 100.0
    original_loss = midtraining_loss(similarity, hard_negative_logits, counts, distinct_doc_ids())
    changed_loss = midtraining_loss(similarity, changed, counts, distinct_doc_ids())
    assert torch.isclose(original_loss, changed_loss)


def test_zero_valid_negatives_equals_pretraining_loss():
    torch.manual_seed(0)
    similarity = torch.randn(BATCH_SIZE, BATCH_SIZE)
    hard_negative_logits = torch.randn(BATCH_SIZE, 3)
    counts = torch.zeros(BATCH_SIZE, dtype=torch.long)
    mid = midtraining_loss(similarity, hard_negative_logits, counts, distinct_doc_ids())
    pre = pretraining_loss(similarity, distinct_doc_ids())
    assert torch.isclose(mid, pre)


def test_valid_hard_negatives_increase_loss():
    # A strong valid hard negative makes the state->action task harder.
    similarity = 5.0 * torch.eye(BATCH_SIZE)
    hard_negative_logits = torch.full((BATCH_SIZE, 2), 5.0)
    counts = torch.full((BATCH_SIZE,), 2)
    mid = midtraining_loss(similarity, hard_negative_logits, counts, distinct_doc_ids())
    assert mid > pretraining_loss(similarity, distinct_doc_ids())


def test_loss_and_gradients_are_finite():
    # Large logits (scale 100), masked documents and rows without any
    # valid hard negative must still give finite values.
    torch.manual_seed(0)
    similarity = (100.0 * torch.randn(BATCH_SIZE, BATCH_SIZE)).requires_grad_()
    hard_negative_logits = (100.0 * torch.randn(BATCH_SIZE, 3)).requires_grad_()
    counts = torch.tensor([0, 3, 0, 1])
    doc_ids = torch.tensor([1, 1, 2, 2])

    loss = midtraining_loss(similarity, hard_negative_logits, counts, doc_ids)
    loss = loss + pretraining_loss(similarity, doc_ids)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(similarity.grad).all()
    assert torch.isfinite(hard_negative_logits.grad).all()
    # Padded slots receive no gradient.
    assert hard_negative_logits.grad[0].abs().sum() == 0
