# Mid-training Specification

## 1. Objective

- Continue training from the best pre-trained
  checkpoint (`specs/03-pretraining.md`).
- Use all eligible released hard-negative embeddings
  (train split of `specs/01-data.md`).
- Improve discrimination between plausible answers.
- Reuse the pre-training model and training engine.
  Mid-training differs only in its data source,
  loss variant, and configuration.

## 2. Loss Function

Bidirectional InfoNCE, extended with hard negatives
in the state-to-action direction.

- In-batch logits `S = scale * Q · Aᵀ`, shape `[B, B]`,
  with the same-document masking from pre-training.
- Hard-negative logits `H[i, k] = scale * Q[i] · N[i, k]`,
  shape `[B, K]`:
  - `N` holds the projected hard negatives.
  - Padded slots (`k ≥ valid_count[i]`) are set to `-inf`.
- Hard-negative weight `w`:
  - Applied as `H + log(w)`.
  - `w = 1.0` leaves the logits unchanged.
  - Verify this definition against the reference recipe.
- State-to-action loss: cross-entropy over the
  combined logits `[S | H]`, shape `[B, B+K]`, with
  target index `i`.
- Action-to-state loss: cross-entropy over the
  columns of `S` only (in-batch negatives).
- `loss = (loss_s2a + loss_a2s) / 2`.
- Samples with no valid hard negatives:
  - All their `H` entries are masked.
  - Their row reduces to the pre-training objective.
  - The diagonal positive keeps every row finite.

## 3. Tensor Shapes

| Tensor                         | Shape          |
|--------------------------------|----------------|
| State embeddings               | `[B, 4096]`    |
| Positive action embeddings     | `[B, 4096]`    |
| Hard-negative embeddings       | `[B, K, 4096]` |
| Valid-negative counts          | `[B]`          |
| Projected hard negatives       | `[B, K, 512]`  |
| In-batch similarity logits     | `[B, B]`       |
| Hard-negative logits           | `[B, K]`       |
| Combined state-to-action logits| `[B, B+K]`     |

`K` is the number of hard-negative slots (at most 10).

## 4. Reference Hyperparameters

All values are configurable. They come from the
independent reproduction's hard-negative recipe,
which is the initial implementation.

| Hyperparameter        | Reference value |
|-----------------------|-----------------|
| Batch size            | 16384 (subject to GPU memory) |
| Max hard negatives    | 10              |
| Optimizer             | AdamW           |
| Learning rate         | 0.001           |
| Weight decay          | 0               |
| LR schedule           | Constant        |
| Training steps        | 1344            |
| Hard-negative weight  | 1.0             |
| Gradient clipping     | 1.0 (global norm) |
| Random seed           | 42 (our choice) |

## 5. Training Procedure

1. Load the state head, action head, and learned
   similarity scale from the best pre-trained checkpoint.
   `logit_scale` keeps training; the computed scale
   is capped at 100 (`specs/02-model.md`).
2. Initialize a new AdamW optimizer. Pre-training
   optimizer state is not reused.
3. For each batch:
   1. Project states and positive actions.
   2. Project hard negatives with the action head.
   3. Compute the extended loss.
   4. Update both heads and the scale.
4. Apply the same mixed precision, FP32 loss,
   gradient clipping, logging, and checkpoint/resume
   rules as `specs/03-pretraining.md`.
5. Record training loss and validation top-1 accuracy.
6. Save the best mid-trained checkpoint, selected
   by validation accuracy. The test split is never
   used for selection.

## 6. Acceptance Criteria

- The weights and scale loaded from the pre-trained
  checkpoint match the saved values.
- Hard negatives are projected by the action head
  into `[B, K, 512]`, and the combined logits are `[B, B+K]`.
- Padded hard negatives are masked. Rows with zero
  valid negatives equal the pre-training loss.
- Same-document in-batch masking is preserved.
- Loss and gradients are finite.
- The pre-training engine is reused, not duplicated.
- Evaluation uses the same held-out Q&A protocol
  as pre-training.

## 7. References

- https://github.com/Contrastive-LM/CLM
- https://github.com/VizuaraAI/system-one-from-scratch
- https://huggingface.co/JaydeepR/clm-8b-repro-heads
