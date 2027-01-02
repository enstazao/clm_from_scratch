# DeepSWE Verification Specification

## 1. Objective

- Use the CLM as a **verifier** for coding agents.
  For each DeepSWE task, pick the best of 4 candidate
  agent trajectories; success means the picked one
  passes the task's tests.
- Initialize from our mid-trained checkpoint
  (`specs/04-midtraining.md`, published as
  `enstazao/clm_from_scratch/midtraining`).
- Fine-tune both projection heads on released
  DeepSWE step embeddings.
- Evaluate best-of-4 on the official 38 task-disjoint
  held-out tasks, with the official protocol.
- Qwen3-8B is not run: every state and action is
  already embedded. Everything runs on a Mac
  (MPS or CPU); no GPU is needed.

## 2. Definitions

- **Trajectory (rollout):** one agent attempt at a task,
  a sequence of steps with a binary outcome
  (`reward = 1` means the tests passed).
- **Step:** one (state, action) pair.
  - State: the chat-templated context before the step,
    truncated to its last 8191 tokens.
  - Action: the raw text of the agent's next action.
  - Both are frozen Qwen3-8B last-token embeddings
    (4096-d, float16, `max_model_len 8192`).
- **Step score:** cosine similarity
  `state_head(s) · action_head(a)` of the L2-normalized
  projections. The learned scale is not applied; it
  does not change rankings.
- **Trajectory score:** mean of the final 12 step scores
  (all steps if fewer than 12).
- **Best-of-4:** among a task's candidates, select the
  highest trajectory score.

## 3. Data Sources

All datasets are MIT-licensed. Pin revisions in the
download manifest, as in `specs/01-data.md`.

| Role | Repository | Revision | Size |
|------|------------|----------|------|
| Training pool | `tarsur385/deepswe-prm-train-embeddings-8k` (mirror: `Contrastive-LM/deepswe-clm-train-embeddings-8k`) | `160ddcf63e4f9a48d5486f5bee2f14d679ba5fad` | 6.2 GB, 16 parquet files |
| Evaluation rollouts | `tarsur385/deepswe-prm-embeddings-8k` | `e57c9483f9cc09eb2328ff41b3aa9c0452dea513` | 0.7 GB, 1 parquet file |
| Official split and head | `Contrastive-LM/deepswe-clm-heads-8k` | `c60876f3fdf7a75dc58d33b776e469b7e903d0ee` | 76 MB |

Training pool (verified from its metadata):
- 405,919 steps, 4,701 trajectories, 113 tasks.
- Every trajectory has `reward = 1`. The pool holds
  only successful trajectories, from several policy
  models (for example Claude Sonnet 5, Gemini, Grok).

Evaluation rollouts:
- 44,409 steps, 449 trajectories, 113 tasks.
- Policy: Claude Opus 5, 4 rollouts per task
  (3 for three tasks).
- The 38 held-out tasks have 151 rollouts, of which
  111 pass.

Columns used:
- `trajectory_id`, `step_idx`, `task_id`, `reward`.
- `state_embedding`, `action_embedding`: fixed lists,
  4096 float16 values each.
- The evaluation file's `fold` and `prm_score` columns
  come from other released heads. Never read them.

## 4. Task Split

Use the official `task_split.json` exactly:

| Split | Tasks | Steps in pool | Use |
|-------|-------|---------------|-----|
| Train | 59 | 224,745 | fine-tuning |
| Validation | 7 | 29,822 | checkpoint selection |
| Held-out | 38 | excluded | best-of-4 test only |

- The 38 held-out tasks equal `heldout_tasks.json`.
  Their pool trajectories (written by other models)
  must be excluded from training and validation.
- 9 pool tasks (19,000 steps) appear in
  `train_tasks.json` but not in `task_split.json`.
  Exclude them to match the official split.
- The evaluation rollouts are never used for training.
- Record the SHA-256 of both split files in `run_info.json`.

## 5. Fine-tuning

Follows the official `--task clm` trainer
(`src/clm/trainer.py` in `Contrastive-LM/CLM`).

Pairs and loss:
- Each training step is one positive pair
  (state, action).
- Loss: bidirectional in-batch InfoNCE, the same
  loss as pre-training.
- Group mask: samples with the same
  `(task_id, step_idx)` are alternatives for the same
  state and are never contrasted (off-diagonal logits
  set to `-inf`).
- Reuse `pretraining_loss` with integer group codes
  in place of document IDs.

| Hyperparameter | Value (official) |
|----------------|------------------|
| Batch size | 512 |
| Optimizer | AdamW, weight decay 0 |
| Peak learning rate | `2e-3 · sqrt(1024/1536) · sqrt(512/1024)` ≈ 1.155e-3 |
| LR schedule | OneCycle: 10% warm-up, cosine decay |
| Gradient clipping | 1.0 (global norm) |
| Epochs | up to 20 |
| Early stopping | patience 5 epochs (improvement > 1e-4) |
| Sampler | random permutation each epoch |
| Seed | 1234 |
| Precision | FP32 (MPS or CPU) |

- `logit_scale` is loaded from the checkpoint and
  keeps training; the scale is capped at 100.
- About 439 steps per epoch; at most about 8,780 steps.

Validation metric (checkpoint selection):
- **Within-task top-1**, computed per validation task
  over up to 4,096 of its steps.
  - Build the step-by-step similarity matrix
    (states × actions), with the same group mask.
  - A hit means the true action ranks first for its state.
- Evaluate at epoch 0 (the initialization) and after
  every epoch.
- Keep the best epoch as `best.pt`; epoch 0 is a valid best.

Reuse:
- Reuse `CLM`, `pretraining_loss`, checkpoint
  save/load, seeding and metric logging.
- New: an epoch-based loop with OneCycle and
  early stopping, as a `deepswe` stage.
- The implementation plan decides between extending
  `Trainer` and a small separate loop.

## 6. Evaluation

Best-of-4 on the 38 held-out tasks (official
`evaluation/bon_eval.py` protocol):

1. Score every step of every held-out rollout.
2. Aggregate each trajectory: mean of its last 12
   step scores.
3. Per task, budget `n = min(4, rollouts)`.
   - Expected success of the top-scoring pick,
     with uniform tie-breaking.
   - Expected random pick = fraction of passing rollouts.
   - Oracle = 1 if any rollout passes.
4. Report means over the 38 tasks, plus counts.

Reference (official head, verified in `verification.json`):

| Selector | Success rate |
|----------|--------------|
| Random pick (pass@1) | 73.7% (28/38) |
| Official CLM head | **81.6% (31/38)** |
| Oracle | 89.5% (34/38) |

Only 13 held-out tasks have mixed outcomes. On the
other 25, all rollouts pass or all fail, so no selector
can change the result. The achievable range is
28–34 of 38, and one task is 2.6 points.

Compared selectors:
1. Random pick (expected).
2. Oracle.
3. Our mid-trained CLM, no fine-tuning (zero-shot).
4. Our fine-tuned CLM (main result).
5. Evaluator check: the official released head
   (`best_head.pt`) scored with our evaluator.
   It must give 31/38; this validates our evaluation
   code and is not a competitor.

Optional:
- Repeat fine-tuning with 3 seeds (1234, 42, 7) and
  report mean and range; runs are cheap.
- Also report within-task top-1 on the validation tasks.

## 7. Memory and Compute (Mac M3, 24 GB)

- Read the parquet files one at a time, keeping only
  the needed rows and columns.
- Tensor sizes (float16 on host, FP32 per batch):
  - train 224,745 × 2 × 4096 ≈ 3.7 GB;
  - validation ≈ 0.5 GB;
  - held-out evaluation ≈ 0.3 GB.
- Fine-tuning: minutes to tens of minutes on MPS,
  with a CPU fallback.
- Evaluation: seconds.

## 8. Outputs

- `runs/deepswe/`: `run_info.json`, `metrics.jsonl`,
  `checkpoints/best.pt`, `final.pt`.
- `results/deepswe_bo4.json`, containing:
  - per selector: rate, successes/38 and picks per task;
  - random, oracle and the mixed-task count;
  - checkpoint SHA-256, dataset revisions and
    split file hashes.

## 9. Acceptance Criteria

- Downloads match the pinned revisions and file sizes.
- Split check:
  - train, validation and held-out tasks are disjoint;
  - counts are 59 / 7 / 38;
  - step counts are 224,745 / 29,822.
- Held-out: 38 tasks, 151 rollouts, 111 passing.
- The evaluator reproduces random 73.7%, oracle 89.5%,
  and 81.6% for the official head.
- Fine-tuning starts from our mid-trained weights,
  with the starting checkpoint's SHA-256 recorded.
- Results for all compared selectors are saved.
- Unit tests with synthetic data cover:
  - the group mask;
  - the last-12 aggregation;
  - best-of-n with ties and short groups;
  - task filtering.

## 10. Known Discrepancies

- The official `split_summary.json` reports 22,576
  training pairs and 66 tasks with successes. The
  released pool has 224,745 steps in the same 59
  training tasks, and successes in all 75 non-held-out
  tasks. The released pool is probably a later or
  larger version. We follow `task_split.json` and the
  released pool, and document the difference.
- The official head was initialized from
  `CLM-v0.1-8B`; ours starts from our reproduction's
  mid-trained head. This is intended: it measures
  our pipeline.
- The evaluation scripts reference
  `Contrastive-LM/deepswe-clm-embeddings-8k`, which
  is not available; use `tarsur385/deepswe-prm-embeddings-8k`.

## 11. References

- https://github.com/Contrastive-LM/CLM
  (`src/clm/trainer.py`, `evaluation/bon_eval.py`)
- https://huggingface.co/Contrastive-LM/deepswe-clm-heads-8k
- https://huggingface.co/datasets/tarsur385/deepswe-prm-train-embeddings-8k
- https://huggingface.co/datasets/tarsur385/deepswe-prm-embeddings-8k
