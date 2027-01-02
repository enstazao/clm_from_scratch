# CLM System Specification

## 1. Objective

Reproduce the Stanford/NVIDIA Contrastive Language
Model (CLM-8B) using publicly released embeddings
and a frozen Qwen3-8B encoder.

The initial scope covers:
- Pre-training on all eligible released data.
- Hard-negative mid-training.
- Held-out Q&A evaluation.
- Checkpoint saving and Hugging Face publication.
- DeepSWE best-of-4 verification (`specs/06-deepswe.md`).

## 2. Architecture

- Base encoder: Qwen3-8B (frozen).
- Encoder embeddings: 4096-dimensional, last-token pooled.
- Two projection heads with separate parameters,
  optimized jointly:
  - State head.
  - Action head.
- Head outputs: L2-normalized 512-dimensional vectors.
- Scoring: cosine similarity multiplied by a learned scale.
- Training objective: bidirectional InfoNCE.

The original language-model vocabulary head is
not used for decision ranking.

Detailed head architecture and optimizer settings
are defined in component specifications.

## 3. Data Sources

- Reuse released embeddings for pre-training,
  mid-training and DeepSWE.
- Held-out document IDs are defined before
  pre-training and excluded from all training data,
  including mid-training hard negatives.

## 4. Training Stages

### Stage 1: Pre-training
- Use all eligible released Nemotron embeddings,
  excluding held-out document IDs.
- Train both projection heads with in-batch negatives.
- Evaluate on the held-out Q&A set.
- Save the pre-trained checkpoint.

### Stage 2: Mid-training
- Initialize from the pre-trained checkpoint.
- Add explicit released hard-negative embeddings.
- Train both projection heads.
- Evaluate with the same held-out Q&A protocol.
- Save the mid-trained checkpoint.

### Stage 3: DeepSWE Verification
- Initialize from the mid-trained checkpoint.
- Fine-tune both heads on released DeepSWE step
  embeddings (official task split).
- Evaluate best-of-4 on the 38 task-disjoint
  held-out tasks.
- Runs on a Mac (MPS or CPU); no GPU is needed.

## 5. Development Environment

- Development rules follow CLAUDE.md.
- Framework: PyTorch.
- Cloud training: one available NVIDIA GPU.
- Planned total cloud budget: $100.
- Use memory-efficient shard loading and
  configurable batch sizes.
- Validate the environment and run smoke tests
  before full training on the cloud GPU.

## 6. Evaluation

- Q&A top-1 accuracy (identical protocol for
  both training stages).
- DeepSWE best-of-4 success rate (reference: 81.6%).
- Training loss.
- Inference latency.
- Training duration and financial cost.

### Reference Results

Reported Q&A top-1 accuracy of the original CLM:

| Stage        | Accuracy |
|--------------|----------|
| Pre-training | 52.1%    |
| Mid-training | 69.2%    |

These are reference results, not guaranteed targets.

## 7. Reproducibility

- Maintain fixed random seeds and evaluation splits.
- Record dataset and model revisions.
- Store hyperparameters in configuration files.
- Save training logs and checkpoints.
- Prevent training and test data leakage.
- Hugging Face publication of results and checkpoints
  requires explicit approval and license verification.

## 8. Constraints

- Never update Qwen3-8B parameters.
- Do not regenerate released training embeddings.
- Keep the implementation simple and modular.
- Optional: data-scaling ablation experiments,
  if budget permits.

## 9. Acceptance Criteria

- Pre-training and mid-training execute successfully.
- Both checkpoints can be saved and reloaded.
- Both stages use an identical Q&A evaluation protocol.
- Mid-training performance is compared with pre-training
  and with the reference results.
- Checkpoints and results are published on Hugging Face
  after approval and license verification.
- All results and limitations are documented honestly.

## 10. Future Work

Out of scope for the initial development:
- Super Mario gameplay with expert trajectories,
  embedding new states and actions with frozen Qwen3-8B.
- Agentic trajectory fine-tuning. The full original
  agentic post-training corpus will not be reproduced.
- Terminal-Bench 2.1 evaluation.

## 11. References

- https://contrastive-lm.notion.site
- https://github.com/Contrastive-LM/CLM
- https://huggingface.co/Contrastive-LM/CLM-v0.1-8B
