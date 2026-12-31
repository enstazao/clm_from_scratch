# Unit tests for src/dataset.py on the synthetic dataset from conftest.py.

import numpy as np
import torch

from conftest import ROWS_PER_CHUNK, SHARED_DOC, doc_id_for, negative_count_for, row_id
from src.dataset import EMBEDDING_DIM, NUM_NEGATIVE_SLOTS, EmbeddingDataset, build_split, read_npy_parallel

TRAIN_CHUNKS = [("shard_00", 0), ("shard_00", 1)]  # 12 pairs
VALIDATION_CHUNKS = [("shard_00", 2)]
TEST_CHUNKS = [("shard_00", 3)]


def make_dataset(synthetic_data):
    return EmbeddingDataset(synthetic_data["qa_root"], TRAIN_CHUNKS,
                            negatives_root=synthetic_data["negatives_root"])


def batch_ids(batch):
    # Pair ids are stored in embedding column 0.
    return batch["states"][:, 0].long().tolist()


def test_batch_dimensions(synthetic_data):
    batch = next(make_dataset(synthetic_data).iter_batches(batch_size=4, seed=0))
    assert batch["states"].shape == (4, EMBEDDING_DIM)
    assert batch["actions"].shape == (4, EMBEDDING_DIM)
    assert batch["hard_negatives"].shape == (4, NUM_NEGATIVE_SLOTS, EMBEDDING_DIM)
    assert batch["valid_negative_counts"].shape == (4,)
    assert batch["doc_ids"].shape == (4,)
    assert batch["states"].dtype == torch.float16
    assert batch["doc_ids"].dtype == torch.int64


def test_question_answer_negative_alignment(synthetic_data):
    for batch in make_dataset(synthetic_data).iter_batches(batch_size=5, seed=0):
        ids = batch["states"][:, 0]
        assert torch.equal(batch["actions"][:, 0], ids)
        for row, identifier in enumerate(ids.long().tolist()):
            count = int(batch["valid_negative_counts"][row])
            assert count == negative_count_for(identifier)
            # Real negatives carry the pair id; padded slots are all zero.
            assert torch.all(batch["hard_negatives"][row, :count, 0] == identifier)
            assert torch.all(batch["hard_negatives"][row, count:] == 0)


def test_doc_ids_preserve_equality(synthetic_data):
    # Integer doc ids must be equal exactly when the document strings are
    # equal, including pairs that come from different chunks (ids 6 and 7).
    batch = next(make_dataset(synthetic_data).iter_batches(batch_size=12, shuffle=False))
    ids = batch_ids(batch)
    # Pair id -> (chunk, row) -> document string, as written by conftest.py.
    documents = [doc_id_for((i - 1) // ROWS_PER_CHUNK, (i - 1) % ROWS_PER_CHUNK) for i in ids]
    for i in range(len(ids)):
        for j in range(len(ids)):
            same_document = documents[i] == documents[j]
            assert (batch["doc_ids"][i] == batch["doc_ids"][j]).item() == same_document


def test_deterministic_shuffling(synthetic_data):
    dataset = make_dataset(synthetic_data)

    def order(seed, epoch):
        return [i for b in dataset.iter_batches(batch_size=4, seed=seed, epoch=epoch) for i in batch_ids(b)]

    assert order(seed=1, epoch=0) == order(seed=1, epoch=0)  # reproducible
    assert order(seed=1, epoch=0) != order(seed=1, epoch=1)  # reshuffled each epoch
    assert sorted(order(seed=1, epoch=0)) == list(range(1, 13))  # every pair exactly once

    # Resuming with start_batch continues the same order.
    full = list(dataset.iter_batches(batch_size=4, seed=1, epoch=0))
    resumed = list(dataset.iter_batches(batch_size=4, seed=1, epoch=0, start_batch=1))
    assert [batch_ids(b) for b in resumed] == [batch_ids(b) for b in full[1:]]


def test_held_out_documents_are_excluded_from_training(synthetic_data):
    # Two training pairs belong to held-out documents:
    # - pair id 1 (chunk 0) has SHARED_DOC, which also appears in test chunk 3;
    # - pair id 12 (chunk 1) has doc_6, which also appears in validation chunk 2 (id 13).
    held_out_ids = {row_id(0, 0), row_id(1, ROWS_PER_CHUNK - 1)}
    assert doc_id_for(0, 0) == doc_id_for(3, 0) == SHARED_DOC
    assert doc_id_for(1, ROWS_PER_CHUNK - 1) == doc_id_for(2, 0)

    train = build_split("train", "pretraining", synthetic_data["qa_root"],
                        validation_chunks=VALIDATION_CHUNKS, test_chunks=TEST_CHUNKS)
    assert train.chunks == TRAIN_CHUNKS  # held-out chunks are not training chunks
    ids = [i for b in train.iter_batches(batch_size=4, seed=0) for i in batch_ids(b)]
    assert held_out_ids.isdisjoint(ids)
    assert sorted(ids) == sorted(set(range(1, 13)) - held_out_ids)
    assert train.num_samples == len(TRAIN_CHUNKS) * ROWS_PER_CHUNK - len(held_out_ids)

    # Same exclusion for mid-training.
    mid = build_split("train", "midtraining", synthetic_data["qa_root"], synthetic_data["negatives_root"],
                      validation_chunks=VALIDATION_CHUNKS, test_chunks=TEST_CHUNKS)
    mid_ids = [i for b in mid.iter_batches(batch_size=4, seed=0) for i in batch_ids(b)]
    assert held_out_ids.isdisjoint(mid_ids)

    # The test split keeps the shared document; it only drops questions
    # without all 10 valid negatives.
    test = build_split("test", "pretraining", synthetic_data["qa_root"], synthetic_data["negatives_root"],
                       validation_chunks=VALIDATION_CHUNKS, test_chunks=TEST_CHUNKS)
    test_ids = [i for b in test.iter_batches(batch_size=4, shuffle=False) for i in batch_ids(b)]
    expected = [row_id(3, r) for r in range(ROWS_PER_CHUNK)
                if negative_count_for(row_id(3, r)) == NUM_NEGATIVE_SLOTS]
    assert test_ids == expected


def test_evaluation_splits_have_all_ten_negatives(synthetic_data):
    # Every validation and test question has 11 candidates (1 gold + 10 negatives).
    for split in ("validation", "test"):
        dataset = build_split(split, "pretraining", synthetic_data["qa_root"], synthetic_data["negatives_root"],
                              validation_chunks=VALIDATION_CHUNKS, test_chunks=TEST_CHUNKS)
        assert dataset.num_samples > 0
        for batch in dataset.iter_batches(batch_size=4, shuffle=False):
            assert torch.all(batch["valid_negative_counts"] == NUM_NEGATIVE_SLOTS)


def test_parallel_npy_reader_matches_numpy(tmp_path):
    # Uneven sizes check the byte-range splitting across threads.
    for shape, dtype in (((7, 13), np.float16), ((5, 3, 11), np.float16), ((9,), np.uint8), ((0, 4), np.float16)):
        expected = np.random.default_rng(0).random(shape).astype(dtype) if 0 not in shape else np.zeros(shape, dtype)
        path = str(tmp_path / f"array_{len(shape)}_{shape[0]}.npy")
        np.save(path, expected)
        for num_threads in (1, 3, 8):
            assert np.array_equal(read_npy_parallel(path, num_threads), expected)


def test_batches_match_plan_with_prefetching(synthetic_data):
    # Batches from the prefetching reader follow plan_batches exactly,
    # including batches that span two chunks and resumed iteration.
    dataset = make_dataset(synthetic_data)
    for start_batch in (0, 2):
        planned = [sorted(i + 1 + ROWS_PER_CHUNK * position for position, rows in segments for i in rows)
                   for segments in dataset.plan_batches(batch_size=5, seed=3, epoch=1)][start_batch:]
        loaded = [sorted(batch_ids(b)) for b in dataset.iter_batches(batch_size=5, seed=3, epoch=1,
                                                                    start_batch=start_batch)]
        assert loaded == planned


def test_incomplete_final_batch_is_kept(synthetic_data):
    dataset = make_dataset(synthetic_data)
    batches = list(dataset.iter_batches(batch_size=5, seed=0))
    assert [b["states"].shape[0] for b in batches] == [5, 5, 2]
    assert dataset.num_batches(5) == 3
    assert sorted(i for b in batches for i in batch_ids(b)) == list(range(1, 13))
