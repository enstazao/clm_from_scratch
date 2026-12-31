# Model Specification

## 1. Projection Head

A multilayer perceptron mapping one frozen Qwen3-8B
embedding to the shared 512-dimensional space.

| Layer   | Dimensions  |
|---------|-------------|
| Input   | 4096        |
| Hidden1 | 1536        |
| Hidden2 | 1536        |
| Output  | 512         |

- Activation: GELU.
- One LayerNorm, after the second Linear layer.
- No dropout or residual connections; all Linear
  layers have biases.
- Final output is L2-normalized.
- Layer ordering (verified against the official
  `src/clm/heads.py` with `depth=3, layernorm=True,
  residual=False`):

  ```
  Linear(4096→1536) → GELU
  → Linear(1536→1536) → LayerNorm → GELU
  → Linear(1536→512) → L2 normalize
  ```
- Default PyTorch initialization (no custom init in
  the reference).

## 2. CLM Model

- Two independent instances of the projection head:
  - State head: projects questions/states.
  - Action head: projects answers/actions.
- The heads share no parameters.
- Both heads are optimized jointly by one optimizer.
- No Qwen model is loaded during the initial scope
  (pre-training and mid-training); inputs are
  precomputed embeddings.
- Heads are initialized from scratch with a fixed,
  recorded seed.

## 3. Similarity

- Similarity is the dot product of L2-normalized
  embeddings (cosine similarity), multiplied by a
  learned scale.
- Parameterization (CLIP-style, as in the reference):
  - Learnable scalar `logit_scale`, initialized to
    `log(1 / 0.07)` (temperature 0.07, scale ≈ 14.29).
  - `scale = exp(logit_scale)`, which is always positive.
  - `scale` is clamped to at most 100 when computed
    in the forward pass; the parameter itself is
    not clamped.
- `similarity = scale * (state_projection · action_projection)`.

## 4. Tensor Shapes

| Tensor                      | Shape          |
|-----------------------------|----------------|
| State input                 | `[B, 4096]`    |
| Action input                | `[B, 4096]`    |
| Projected states            | `[B, 512]`     |
| Projected actions           | `[B, 512]`     |
| Pairwise similarity matrix  | `[B, B]`       |
| Hard-negative input         | `[B, K, 4096]` |
| Projected hard negatives    | `[B, K, 512]`  |
| State–hard-negative scores  | `[B, K]`       |

- `B` is the batch size; `K` is the number of
  hard-negative slots (up to 10).
- Hard negatives are projected with the action head.
- Padded hard-negative scores are masked as defined
  in `specs/01-data.md`.

## 5. Checkpoint Format

Each checkpoint contains:
- State head weights.
- Action head weights.
- Learned similarity scale (`logit_scale`).
- Model configuration (dimensions, activation,
  normalization, layer ordering).

Head parameter names match the official CLM code,
so official heads load without remapping:
- Head state dict keys: `inp.*`, `hidden.0.*`,
  `norms.0.*`, `out.*`.
- Official checkpoint top-level keys: `state_head`,
  `action_head`, `logit_scale`, `cfg`.

These keys come from the reference source code; the
contents of the released `.pt` files are still to
be verified once downloading is approved.

## 6. Acceptance Criteria

- Input and output shapes match Section 4.
- Projected embeddings have unit L2 norm.
- State and action heads have separate parameters.
- Similarity scores and gradients are finite.
- Similarity scale stays within (0, 100].
- About 18.9 million trainable parameters:
  - Per head: 9,443,840.
    - 4096×1536 + 1536×1536 + 1536×512 weights.
    - Plus biases and one LayerNorm.
  - Two heads plus the scale: 18,887,681.
- Checkpoints save and reload with identical outputs.

## 7. References

- https://github.com/Contrastive-LM/CLM
- https://github.com/VizuaraAI/system-one-from-scratch
- https://huggingface.co/JaydeepR/clm-8b-repro-heads
