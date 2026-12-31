import math

import torch


def _in_batch_terms(similarity: torch.Tensor, doc_ids: torch.Tensor):
    logits = similarity.float()  # [B, B], FP32 for stable logsumexp

    # Off-diagonal pairs from the same document are likely false
    # negatives: exclude them from the softmax by setting them to -inf.
    same_document = doc_ids.unsqueeze(1) == doc_ids.unsqueeze(0)  # [B, B] bool
    same_document.fill_diagonal_(False)  # never mask the positives
    logits = logits.masked_fill(same_document, float("-inf"))

    # Every row and column keeps its finite diagonal entry, so each
    # logsumexp below is finite.
    positive_logits = logits.diagonal()  # [B], a view, no copy
    row_logsumexp = torch.logsumexp(logits, dim=1)  # [B]
    column_logsumexp = torch.logsumexp(logits, dim=0)  # [B]
    return positive_logits, row_logsumexp, column_logsumexp


def pretraining_loss(similarity: torch.Tensor, doc_ids: torch.Tensor) -> torch.Tensor:
    positive_logits, row_logsumexp, column_logsumexp = _in_batch_terms(similarity, doc_ids)
    state_to_action_loss = (row_logsumexp - positive_logits).mean()
    action_to_state_loss = (column_logsumexp - positive_logits).mean()
    return (state_to_action_loss + action_to_state_loss) / 2


def midtraining_loss(
    similarity: torch.Tensor,
    hard_negative_logits: torch.Tensor,
    valid_negative_counts: torch.Tensor,
    doc_ids: torch.Tensor,
    hard_negative_weight: float = 1.0,
) -> torch.Tensor:

    positive_logits, row_logsumexp, column_logsumexp = _in_batch_terms(similarity, doc_ids)

    # Hard-negative logits in FP32, shifted by log(w).
    hard_logits = hard_negative_logits.float() + math.log(hard_negative_weight)  # [B, K]

    # Padded slots (index >= valid count) are excluded with -inf.
    num_slots = hard_logits.shape[1]
    slot_index = torch.arange(num_slots, device=hard_logits.device)  # [K]
    is_padding = slot_index.unsqueeze(0) >= valid_negative_counts.unsqueeze(1)  # [B, K]
    hard_logits = hard_logits.masked_fill(is_padding, float("-inf"))

    # Combine the in-batch row logsumexp with the hard negatives: [B, 1+K].
    # The first column is always finite, so rows with zero valid hard
    # negatives reduce exactly to the pre-training state->action loss.
    combined = torch.cat([row_logsumexp.unsqueeze(1), hard_logits], dim=1)  # [B, 1+K]
    state_to_action_loss = (torch.logsumexp(combined, dim=1) - positive_logits).mean()

    # Action->state direction is unchanged: in-batch negatives only.
    action_to_state_loss = (column_logsumexp - positive_logits).mean()
    return (state_to_action_loss + action_to_state_loss) / 2
