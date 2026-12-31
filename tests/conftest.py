# Shared pytest setup: makes `src` importable and builds a tiny synthetic
# dataset on disk with the same layout as the released stores
# (src/dataset.py). No real data is downloaded.

import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import EMBEDDING_DIM, NUM_NEGATIVE_SLOTS  # noqa: E402

ROWS_PER_CHUNK = 6
NUM_CHUNKS = 4  # shard_00 chunks 0-3
SHARED_DOC = "doc_shared"  # appears in chunk 0 (train) and chunk 3 (test)


def row_id(chunk_index, row):
    # Unique id per pair, starting at 1 so it never equals zero padding.
    return chunk_index * ROWS_PER_CHUNK + row + 1


def doc_id_for(chunk_index, row):
    # Two consecutive pairs share a document, except the shared document.
    if (chunk_index, row) in ((0, 0), (3, 0)):
        return SHARED_DOC
    return f"doc_{row_id(chunk_index, row) // 2}"


def negative_count_for(identifier):
    # A mix of none, some (padded) and all 10 valid negatives.
    return (0, 3, NUM_NEGATIVE_SLOTS, NUM_NEGATIVE_SLOTS)[identifier % 4]


def _write_chunk(qa_root, negatives_root, chunk_index):
    # Each embedding stores its pair id in column 0, so tests can check
    # that questions, answers and negatives stay aligned.
    shard_dir_qa = os.path.join(qa_root, "shard_00")
    shard_dir_neg = os.path.join(negatives_root, "shard_00")
    os.makedirs(shard_dir_qa, exist_ok=True)
    os.makedirs(shard_dir_neg, exist_ok=True)
    stem = f"chunk_{chunk_index:04d}"

    ids = np.array([row_id(chunk_index, r) for r in range(ROWS_PER_CHUNK)])
    states = np.zeros((ROWS_PER_CHUNK, EMBEDDING_DIM), dtype=np.float16)
    states[:, 0] = ids
    states[:, 1] = 1.0  # non-zero second feature keeps vectors distinct
    actions = states.copy()
    actions[:, 1] = -1.0

    counts = np.array([negative_count_for(i) for i in ids], dtype=np.uint8)
    negatives = np.zeros((ROWS_PER_CHUNK, NUM_NEGATIVE_SLOTS, EMBEDDING_DIM), dtype=np.float16)
    for row, count in enumerate(counts):
        negatives[row, :count, 0] = ids[row]  # real negatives carry the pair id
        negatives[row, :count, 2] = np.arange(1, count + 1)  # distinct negatives
    # Padded slots (index >= count) stay all zero, as in the released data.

    metadata = pa.table({
        "doc_id": pa.array([doc_id_for(chunk_index, r) for r in range(ROWS_PER_CHUNK)]),
        "pair_idx": pa.array(np.arange(ROWS_PER_CHUNK), type=pa.uint16()),
    })
    np.save(os.path.join(shard_dir_qa, stem + "_q.npy"), states)
    np.save(os.path.join(shard_dir_qa, stem + "_a.npy"), actions)
    pq.write_table(metadata, os.path.join(shard_dir_qa, stem + "_meta.parquet"))
    np.save(os.path.join(shard_dir_neg, stem + "_n.npy"), negatives)
    np.save(os.path.join(shard_dir_neg, stem + "_ncnt.npy"), counts)
    pq.write_table(metadata, os.path.join(shard_dir_neg, stem + "_nmeta.parquet"))


@pytest.fixture
def synthetic_data(tmp_path):
    # Returns the two dataset roots of a 4-chunk synthetic dataset.
    qa_root = str(tmp_path / "pretraining")
    negatives_root = str(tmp_path / "midtraining")
    for chunk_index in range(NUM_CHUNKS):
        _write_chunk(qa_root, negatives_root, chunk_index)
    return {"qa_root": qa_root, "negatives_root": negatives_root}
