# Evaluation Specification

## 1. Objective

- Evaluate the pre-trained and mid-trained CLM checkpoints.
- Measure the improvement from hard-negative training.
- Compare all models on identical evaluation data.

This protocol is also the validation accuracy used
for checkpoint selection in `specs/03-pretraining.md`
and `specs/04-midtraining.md`.

## 2. Evaluation Data

- Use the validation and test splits from
  `specs/01-data.md`.
- Candidates per question:
  - One correct answer.
  - Up to 10 valid hard-negative answers, taken from
    the mid-training dataset rows of the held-out
    `doc_id`s.
- Exclude questions with no valid negatives.
- Mask padded candidates so they can never be selected.
- Shuffle each question's candidates with a fixed,
  recorded seed. Retain the correct-answer index.
- Save the resulting candidate sets so every model
  is scored on exactly the same samples and order.

## 3. Evaluation Procedure

1. Load the selected checkpoint.
2. Set the model to evaluation mode and disable
   gradient computation.
3. Project questions with the state head.
4. Project candidates with the action head.
5. Score each question against its own candidates only.
6. Predict the highest-scoring valid candidate.
   Ties resolve to the lowest index.
7. Compare the prediction with the correct index.

The similarity scale does not change the ranking,
but it is applied for consistency with training.

## 4. Evaluation Tensor Shapes

| Tensor               | Shape             |
|----------------------|-------------------|
| Questions            | `[B, 4096]`       |
| Candidates           | `[B, K+1, 4096]`  |
| Candidate validity mask | `[B, K+1]`     |
| Correct index        | `[B]`             |
| Projected questions  | `[B, 512]`        |
| Projected candidates | `[B, K+1, 512]`   |
| Similarity scores    | `[B, K+1]`        |

`K` is at most 10. Masked scores are set to `-inf`.

## 5. Baselines

| Baseline              | Scoring |
|-----------------------|---------|
| Random                | Uniform over valid candidates. Expected accuracy is the mean of `1 / num_valid_candidates`. |
| Raw Qwen cosine       | Cosine similarity of the raw 4096-d embeddings, with no heads. |
| Our pre-trained CLM   | Best pre-training checkpoint. |
| Our mid-trained CLM   | Best mid-training checkpoint. |
| Official CLM heads    | Released checkpoints, where available and compatible (`specs/02-model.md`). Downloading them requires approval. |

## 6. Metrics

- Top-1 accuracy.
- Number of evaluated questions.
- Number of correct predictions.
- Improvement in percentage points:
  - Mid-training over pre-training.
  - Each model over the baselines.
- Evaluation duration.
- Head-scoring latency (per batch and per question).
  This covers only projection and scoring; Qwen
  embedding generation is excluded.

## 7. Reference Results

| Stage (original CLM) | Top-1 accuracy |
|----------------------|----------------|
| Pre-training         | 52.1%          |
| Mid-training         | 69.2%          |

These are reference results, not targets. Any
comparison must state differences in evaluation
splits, candidate construction, and candidate counts.

## 8. Output

- Save results as JSON, one file per model and split.
- Record:
  - Checkpoint identity (path and hash).
  - Dataset revision.
  - Split name.
  - Candidate seed.
  - Number of candidates.
  - Relevant configuration.
- Validation results are used for checkpoint selection.
- Test results are produced only for final reporting
  and never used for selection or tuning.

## 9. Acceptance Criteria

- Candidates are ranked correctly; padded candidates
  are never selected.
- No gradients or parameter updates during evaluation;
  weights are unchanged afterwards.
- All models are scored on identical test samples.
- Repeated runs give identical results.
- The report clearly compares pre-training,
  mid-training, baselines, and reference results.
