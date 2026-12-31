# Pre-training Specification

## 1. Objective

- Train the state and action projection heads
  (`specs/02-model.md`) from scratch.
- Use all eligible released Q&A embeddings
  (train split of `specs/01-data.md`).
- The Qwen encoder is never loaded; training uses
  precomputed embeddings only.

## 2. Loss Function

Bidirectional InfoNCE over a batch of `B` pairs.

- Similarity matrix `S = scale * Q · Aᵀ`, shape `[B, B]`:
  - `Q`: projected states (questions), `[B, 512]`.
  - `A`: projected actions (answers), `[B, 512]`.
- Diagonal `S[i, i]`: positive pairs.
- Off-diagonal `S[i, j]`: in-batch negatives.
- False-negative masking:
  - Off-diagonal entries where `doc_id[i] == doc_id[j]`
    are excluded from the softmax (set to `-inf`).
  - Diagonal entries are never masked.
- Loss:
  - `loss_s2a`: cross-entropy over rows of `S`
    (target index `i`).
  - `loss_a2s`: cross-entropy over columns of `S`.
  - `loss = (loss_s2a + loss_a2s) / 2`.

## 3. Reference Hyperparameters

All values are configurable.

| Hyperparameter     | Reference value |
|--------------------|-----------------|
| Batch size         | 16384           |
| Optimizer          | AdamW           |
| Learning rate      | 0.00653         |
| Weight decay       | 0               |
| LR schedule        | Constant        |
| Gradient clipping  | 1.0 (global norm) |
| Training steps     | 30000           |
| Random seed        | 42 (our choice) |

These values come from the independent reproduction
recipe. The actual batch size and total steps depend
on GPU benchmarking and the approved compute budget.

## 4. Training Procedure

Each step:
1. Load a batch of precomputed question/answer
   embeddings and their `doc_id`s.
2. Forward through the state and action heads.
3. Compute the similarity matrix and the masked
   bidirectional loss. The scale is
   `exp(logit_scale)`, capped at 100 when computed
   (`specs/02-model.md`).
4. Backpropagate, clip gradients, and update the
   heads and `logit_scale`.

Requirements:
- Mixed precision:
  - BF16 where supported.
  - Otherwise FP16 with loss scaling.
  - FP32 fallback on CPU.
- Numerically stable loss:
  - Compute similarities and cross-entropy in FP32.
  - Use log-sum-exp-based cross-entropy.
- Logging:
  - Training loss, learning rate, similarity scale
    and throughput.
  - Periodic validation top-1 accuracy on the
    validation split only.

## 5. Checkpointing

- Each checkpoint saves:
  - Model state (`specs/02-model.md` format).
  - Optimizer state.
  - Mixed-precision loss-scaler state, if used.
  - Configuration.
  - Training progress: step, data position, RNG states.
- Training can resume from the latest checkpoint
  and continue identically.
- Keep a latest checkpoint and a best checkpoint.
- The best checkpoint is selected by validation
  top-1 accuracy. The test split is never used for
  selection.

## 6. Acceptance Criteria

- Bidirectional loss matches a reference
  computation on a small example.
- Same-document off-diagonal pairs are masked;
  diagonal positives are preserved.
- Loss and gradients are finite.
- Trainable parameters change after an update;
  no Qwen parameters exist in the optimizer.
- Every eligible training pair is visited (logged
  count matches the train split size per epoch).
- Checkpoints save, reload, and resume training.

## 7. References

- https://github.com/Contrastive-LM/CLM
- https://github.com/VizuaraAI/system-one-from-scratch
- https://huggingface.co/JaydeepR/clm-8b-repro-heads
