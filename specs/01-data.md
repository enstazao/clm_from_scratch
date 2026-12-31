# Data Specification

## 1. Dataset Sources

| Stage        | Hugging Face dataset |
|--------------|----------------------|
| Pre-training | https://huggingface.co/datasets/Contrastive-LM/CLM-v0.1-Pretrain-Nemotron |
| Mid-training | https://huggingface.co/datasets/jackyk02/nemotron_dqa_qwen3_8b_neg_embeddings |

- Pin and record the dataset revision (commit hash)
  of each repository.
- Reuse released embeddings. Do not regenerate them.

## 2. Dataset Format

- Precomputed Qwen3-8B embeddings, 4096-dimensional,
  last-token pooled.
- Embeddings stored as NumPy arrays; metadata stored
  as Parquet.
- Arrays:
  - Questions: `[num_pairs, 4096]`.
  - Answers: `[num_pairs, 4096]`.
  - Hard negatives (mid-training): `[num_pairs, 10, 4096]`,
    up to 10 negatives per pair, padded.
  - Valid-negative counts: `[num_pairs]`, values 0–10,
    marking how many negatives are real.
- Metadata identifiers: `doc_id`, `pair_idx`.
- Actual filenames, shard/chunk naming, and dtypes
  must be verified against the repository layout
  before implementation.

## 3. Data Alignment

- Match question, answer, and negative rows by
  `(doc_id, pair_idx)`, not by position alone.
- Validate per chunk:
  - Row counts agree across arrays and metadata.
  - Embedding dimension is 4096.
  - Dtypes match the documented dtype.
  - Valid-negative counts are within 0–10.
- Mask padded hard negatives (index ≥ valid count)
  so they never contribute to the loss or metrics.
- Fail loudly on any mismatch; never silently
  drop or reorder rows.

## 4. Data Splitting

| Split      | Source (proposed)        |
|------------|--------------------------|
| Test       | `shard_00`, chunks 28–29 |
| Validation | `shard_00`, chunk 27     |
| Train      | All remaining eligible data |

- Splits are defined by document, not by pair.
- Collect the `doc_id` sets of the validation and
  test chunks before any training.
- If a `doc_id` appears in both validation and test,
  assign it to test.
- Exclude every validation and test `doc_id` from
  pre-training and mid-training data, wherever it
  appears.
- If negative-source identifiers are available,
  exclude hard negatives drawn from held-out documents.
- Save the held-out `doc_id` lists with the dataset
  revision so splits are reproducible.

## 5. Data Loading

- Validate chunks through NumPy memory maps (headers
  only, no full reads).
- Read one chunk at a time fully into RAM with parallel
  sequential reads, and prefetch the next chunk in the
  background; never hold more than a few chunks in RAM.
- Configurable batch size.
- Deterministic shuffling from a recorded seed.
- Resumable downloads via the Hugging Face cache.
- Check available disk space against the expected
  download size before downloading.
- Keep a single local copy of each dataset; read
  from the cache instead of duplicating files.
- Record a manifest of the expected files for the
  pinned revision. Check the local chunks against it,
  so a chunk that is missing entirely is reported.

## 6. Acceptance Criteria

- Embedding shapes are correct (`4096` per vector,
  `10` negative slots).
- Questions, answers, and negatives are correctly
  aligned by `(doc_id, pair_idx)`.
- No `doc_id` overlaps between train, validation,
  and test, in either training stage.
- Padded negatives are masked.
- Batch generation uses memory-mapped, chunked reads.
- Splits are identical across runs with the same
  seed and dataset revision.
