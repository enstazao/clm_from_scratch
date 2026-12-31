import glob
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

# Implements specs/01-data.md.
#
# Repository layout (verified from the Hugging Face file listings):
#   Q&A store:      shard_XX/chunk_NNNN_q.npy      float16 [rows, 4096]
#                   shard_XX/chunk_NNNN_a.npy      float16 [rows, 4096]
#                   shard_XX/chunk_NNNN_meta.parquet   doc_id, pair_idx
#   Negative store: shard_00/chunk_NNNN_n.npy      float16 [rows, 10, 4096]
#                   shard_00/chunk_NNNN_ncnt.npy   uint8   [rows]
#                   shard_00/chunk_NNNN_nmeta.parquet  doc_id, pair_idx
# Negative chunk rows are aligned row-for-row with the Q&A chunk of the
# same name; this is checked through doc_id and pair_idx.

EMBEDDING_DIM = 4096
NUM_NEGATIVE_SLOTS = 10
EMBEDDING_DTYPE = np.float16

# Held-out chunks, identified as (shard name, chunk index).
VALIDATION_CHUNKS = (("shard_00", 27),)
TEST_CHUNKS = (("shard_00", 28), ("shard_00", 29))

QA_SUFFIXES = ("_q.npy", "_a.npy", "_meta.parquet")
NEGATIVE_SUFFIXES = ("_n.npy", "_ncnt.npy", "_nmeta.parquet")
CHUNK_FILE_PATTERN = re.compile(r"(shard_\d+)/chunk_(\d+)_")


class DatasetValidationError(ValueError):
    pass


# ---------------------------------------------------------------------------
# File discovery and metadata
# ---------------------------------------------------------------------------

def chunk_stem(root, chunk):
    # ("shard_00", 7) -> <root>/shard_00/chunk_0007
    shard, index = chunk
    return os.path.join(root, shard, f"chunk_{index:04d}")


def discover_chunks(root, suffixes):
    # Find every chunk that has at least one of the expected files, then
    # require all of them, so an incomplete chunk is reported, not skipped.
    # TODO: a chunk with none of its files present is still undetected here;
    # check discovered chunks against the complete dataset manifest
    # (specs/01-data.md, Section 5) once the download step exists.
    chunks = set()
    for suffix in suffixes:
        for path in glob.glob(os.path.join(root, "shard_*", f"chunk_*{suffix}")):
            match = CHUNK_FILE_PATTERN.search(path.replace(os.sep, "/"))
            if match:
                chunks.add((match.group(1), int(match.group(2))))
    if not chunks:
        raise FileNotFoundError(f"No chunks with files {suffixes} found under {root}")

    missing = [
        chunk_stem(root, chunk) + suffix
        for chunk in sorted(chunks)
        for suffix in suffixes
        if not os.path.exists(chunk_stem(root, chunk) + suffix)
    ]
    if missing:
        raise FileNotFoundError("Missing dataset files:\n" + "\n".join(missing))
    return sorted(chunks)


READ_THREADS = 8  # parallel readers per file; ~8x faster on network storage


def read_npy_parallel(path, num_threads=READ_THREADS):
    # Read a .npy file fully into RAM, splitting the byte range across
    # threads that each do one large sequential read. The header (shape,
    # dtype, data offset) comes from a memory map, which reads no data.
    header = np.load(path, mmap_mode="r")
    if not header.flags.c_contiguous:
        raise DatasetValidationError(f"{path}: expected a C-ordered array")
    shape, dtype, offset = header.shape, header.dtype, header.offset
    del header

    array = np.empty(shape, dtype=dtype)
    buffer = memoryview(array.reshape(-1).view(np.uint8))
    total_bytes = buffer.nbytes
    if total_bytes == 0:
        return array
    piece = -(-total_bytes // num_threads)

    def read_piece(start):
        view = buffer[start:min(start + piece, total_bytes)]
        with open(path, "rb", buffering=0) as file:
            file.seek(offset + start)
            while view.nbytes:
                count = file.readinto(view)
                if not count:
                    raise DatasetValidationError(f"{path}: file ended early")
                view = view[count:]

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        list(pool.map(read_piece, range(0, total_bytes, piece)))
    return array


def read_metadata(path):
    table = pq.read_table(path, columns=["doc_id", "pair_idx"])
    return table.combine_chunks()


def held_out_document_ids(qa_root, validation_chunks, test_chunks):
    # Collect the doc_id sets of the held-out chunks before any training.
    # A document in both validation and test chunks is assigned to test.
    def unique_doc_ids(chunks):
        arrays = [read_metadata(chunk_stem(qa_root, c) + "_meta.parquet").column("doc_id").chunk(0)
                  for c in chunks]
        return pc.unique(pa.concat_arrays(arrays)) if arrays else pa.array([], pa.string())

    test_doc_ids = unique_doc_ids(test_chunks)
    validation_doc_ids = unique_doc_ids(validation_chunks)
    in_test = pc.is_in(validation_doc_ids, value_set=test_doc_ids)
    validation_doc_ids = validation_doc_ids.filter(pc.invert(in_test))
    return validation_doc_ids, test_doc_ids


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _check(condition, message):
    if not condition:
        raise DatasetValidationError(message)


def validate_chunk(qa_root, chunk, negatives_root=None):
    # Validate one chunk using memory maps (headers only, no full reads).
    # Returns the number of rows.
    qa_stem = chunk_stem(qa_root, chunk)
    states = np.load(qa_stem + "_q.npy", mmap_mode="r")
    actions = np.load(qa_stem + "_a.npy", mmap_mode="r")
    metadata = read_metadata(qa_stem + "_meta.parquet")
    num_rows = states.shape[0]

    _check(states.ndim == 2 and states.shape[1] == EMBEDDING_DIM,
           f"{qa_stem}_q.npy: expected [rows, {EMBEDDING_DIM}], got {states.shape}")
    _check(actions.shape == states.shape,
           f"{qa_stem}_a.npy: shape {actions.shape} != question shape {states.shape}")
    _check(states.dtype == EMBEDDING_DTYPE and actions.dtype == EMBEDDING_DTYPE,
           f"{qa_stem}: expected {np.dtype(EMBEDDING_DTYPE)}, got {states.dtype}/{actions.dtype}")
    _check(metadata.num_rows == num_rows,
           f"{qa_stem}_meta.parquet: {metadata.num_rows} rows != {num_rows} embedding rows")

    if negatives_root is None:
        return num_rows

    negative_stem = chunk_stem(negatives_root, chunk)
    negatives = np.load(negative_stem + "_n.npy", mmap_mode="r")
    counts = np.load(negative_stem + "_ncnt.npy")  # small: one byte per row
    negative_metadata = read_metadata(negative_stem + "_nmeta.parquet")

    _check(negatives.shape == (num_rows, NUM_NEGATIVE_SLOTS, EMBEDDING_DIM),
           f"{negative_stem}_n.npy: expected {(num_rows, NUM_NEGATIVE_SLOTS, EMBEDDING_DIM)}, "
           f"got {negatives.shape}")
    _check(negatives.dtype == EMBEDDING_DTYPE,
           f"{negative_stem}_n.npy: expected {np.dtype(EMBEDDING_DTYPE)}, got {negatives.dtype}")
    _check(counts.shape == (num_rows,) and np.issubdtype(counts.dtype, np.integer),
           f"{negative_stem}_ncnt.npy: expected integer [{num_rows}], got {counts.dtype} {counts.shape}")
    _check(counts.min(initial=0) >= 0 and counts.max(initial=0) <= NUM_NEGATIVE_SLOTS,
           f"{negative_stem}_ncnt.npy: counts outside 0..{NUM_NEGATIVE_SLOTS}")

    # Alignment: row i of the negative store must be the same
    # (doc_id, pair_idx) as row i of the Q&A store.
    for column in ("doc_id", "pair_idx"):
        qa_values = metadata.column(column).to_numpy(zero_copy_only=False)
        negative_values = negative_metadata.column(column).to_numpy(zero_copy_only=False)
        _check(len(qa_values) == len(negative_values) and np.array_equal(qa_values, negative_values),
               f"{negative_stem}_nmeta.parquet: {column} not aligned with {qa_stem}_meta.parquet")

    # Padding: spot-check a few padded rows; slots past the count must be zero.
    padded_rows = np.flatnonzero(counts < NUM_NEGATIVE_SLOTS)[:8]
    for row in padded_rows:
        _check(not np.any(negatives[row, counts[row]:]),
               f"{negative_stem}_n.npy: row {row} has non-zero padding slots")
    return num_rows


# ---------------------------------------------------------------------------
# Dataset and batch iteration
# ---------------------------------------------------------------------------

class EmbeddingDataset:
    # Memory-mapped view over a list of chunks, minus excluded documents.
    # With negatives_root set, batches also carry hard negatives.

    def __init__(self, qa_root, chunks, excluded_doc_ids=None,
                 negatives_root=None, min_valid_negatives=0):
        # min_valid_negatives: keep only pairs with at least this many valid
        # hard negatives (0 keeps all; evaluation uses NUM_NEGATIVE_SLOTS).
        self.qa_root = qa_root
        self.negatives_root = negatives_root
        self.chunks = list(chunks)
        self.include_negatives = negatives_root is not None
        if not 0 <= min_valid_negatives <= NUM_NEGATIVE_SLOTS:
            raise ValueError(f"min_valid_negatives must be in 0..{NUM_NEGATIVE_SLOTS}")
        if min_valid_negatives > 0 and not self.include_negatives:
            raise ValueError("min_valid_negatives needs negatives_root")

        # Per chunk: total rows and eligible row indices.
        # None means every row is eligible (avoids storing large index arrays).
        self.chunk_num_rows = []
        self.chunk_eligible_rows = []
        for chunk in self.chunks:
            num_rows = validate_chunk(qa_root, chunk, negatives_root)
            eligible = np.ones(num_rows, dtype=bool)

            if excluded_doc_ids is not None and len(excluded_doc_ids) > 0:
                doc_ids = read_metadata(chunk_stem(qa_root, chunk) + "_meta.parquet").column("doc_id")
                is_excluded = pc.is_in(doc_ids, value_set=excluded_doc_ids)
                eligible &= ~is_excluded.to_numpy(zero_copy_only=False)

            if min_valid_negatives > 0:
                counts = np.load(chunk_stem(negatives_root, chunk) + "_ncnt.npy")
                eligible &= counts >= min_valid_negatives

            self.chunk_num_rows.append(num_rows)
            self.chunk_eligible_rows.append(None if eligible.all() else np.flatnonzero(eligible).astype(np.int32))

        self.num_samples = sum(self._num_eligible(p) for p in range(len(self.chunks)))

    def _num_eligible(self, position):
        rows = self.chunk_eligible_rows[position]
        return self.chunk_num_rows[position] if rows is None else len(rows)

    def _eligible_rows(self, position):
        rows = self.chunk_eligible_rows[position]
        return np.arange(self.chunk_num_rows[position]) if rows is None else rows

    @staticmethod
    def _check_batch_size(batch_size):
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

    def num_batches(self, batch_size):
        # The last partial batch is kept, so no eligible sample is dropped.
        self._check_batch_size(batch_size)
        return -(-self.num_samples // batch_size)

    def plan_batches(self, batch_size, seed=42, epoch=0, shuffle=True):
        # Yields each batch as a list of (chunk_position, row_indices) segments.
        # Planning never reads embeddings, so resuming can skip batches cheaply.
        # Ordering depends only on (seed, epoch): chunk order is shuffled,
        # then rows within each chunk. Batches may span chunk boundaries.
        self._check_batch_size(batch_size)
        segments, batch_fill = [], 0
        for position in self._chunk_order(seed, epoch, shuffle):
            rows = self._eligible_rows(position)
            if shuffle:
                rows = np.random.default_rng([seed, epoch, int(position)]).permutation(rows)
            start = 0
            while start < len(rows):
                take = min(batch_size - batch_fill, len(rows) - start)
                segments.append((int(position), rows[start:start + take]))
                batch_fill += take
                start += take
                if batch_fill == batch_size:
                    yield segments
                    segments, batch_fill = [], 0
        if segments:
            yield segments

    def _chunk_order(self, seed, epoch, shuffle):
        # Chunk positions in reading order; shuffled per (seed, epoch).
        chunk_order = np.arange(len(self.chunks))
        if shuffle:
            np.random.default_rng([seed, epoch]).shuffle(chunk_order)
        return [int(position) for position in chunk_order]

    def iter_batches(self, batch_size, seed=42, epoch=0, shuffle=True, start_batch=0):
        # Yields batch dictionaries of CPU tensors; the trainer moves them to GPU.
        # Each chunk is read whole into RAM (parallel sequential reads, much
        # faster than scattered row reads on network storage), and the next
        # chunk is read in a background thread while the current one is used.
        # The batch order is the same as plan_batches, so resuming is exact.
        chunk_order = self._chunk_order(seed, epoch, shuffle)
        order_index = {position: i for i, position in enumerate(chunk_order)}
        with ThreadPoolExecutor(max_workers=1) as prefetcher:
            loading = {}  # chunk position -> Future of its arrays

            def request(order_position):
                if order_position < len(chunk_order) and chunk_order[order_position] not in loading:
                    position = chunk_order[order_position]
                    loading[position] = prefetcher.submit(self._read_chunk, position)

            for batch_index, segments in enumerate(self.plan_batches(batch_size, seed, epoch, shuffle)):
                if batch_index < start_batch:
                    continue  # planning only, nothing is read
                positions = [position for position, _ in segments]
                for position in positions:
                    request(order_index[position])
                request(order_index[positions[-1]] + 1)  # prefetch the next chunk

                # Keep only the chunks of this batch and the prefetched one.
                keep = set(positions)
                next_order = order_index[positions[-1]] + 1
                if next_order < len(chunk_order):
                    keep.add(chunk_order[next_order])
                for position in [p for p in loading if p not in keep]:
                    del loading[position]

                chunks = {position: loading[position].result() for position in set(positions)}
                yield self._load_batch(segments, chunks)

    def _read_chunk(self, position):
        # Read one chunk's arrays fully into RAM (one chunk: ~1.6 GB of Q&A,
        # plus ~8 GB of hard negatives in mid-training and evaluation).
        qa_stem = chunk_stem(self.qa_root, self.chunks[position])
        arrays = {
            "states": read_npy_parallel(qa_stem + "_q.npy"),
            "actions": read_npy_parallel(qa_stem + "_a.npy"),
            "doc_ids": read_metadata(qa_stem + "_meta.parquet").column("doc_id").to_numpy(zero_copy_only=False),
        }
        if self.include_negatives:
            negative_stem = chunk_stem(self.negatives_root, self.chunks[position])
            arrays["hard_negatives"] = read_npy_parallel(negative_stem + "_n.npy")
            arrays["valid_negative_counts"] = np.load(negative_stem + "_ncnt.npy")
        return arrays

    def _load_batch(self, segments, chunks):
        # Vectorized gather of each segment's rows from the in-RAM chunks.
        # Rows are sorted as before, so batches are identical to earlier runs
        # (row order inside a batch does not change the loss).
        parts = [{key: array[np.sort(rows)] for key, array in chunks[position].items()}
                 for position, rows in segments]
        if len(parts) == 1:
            arrays = parts[0]
        else:
            arrays = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

        # Map doc_id strings to integers: identical ids get identical integers
        # within the batch, which is all the same-document mask needs.
        _, doc_id_integers = np.unique(arrays["doc_ids"], return_inverse=True)

        batch = {
            "states": torch.from_numpy(arrays["states"]),  # [B, 4096] float16
            "actions": torch.from_numpy(arrays["actions"]),  # [B, 4096] float16
            "doc_ids": torch.from_numpy(doc_id_integers.astype(np.int64)),  # [B]
        }
        if self.include_negatives:
            batch["hard_negatives"] = torch.from_numpy(arrays["hard_negatives"])  # [B, K, 4096]
            batch["valid_negative_counts"] = torch.from_numpy(
                arrays["valid_negative_counts"].astype(np.int64))  # [B]
        return batch


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

def build_split(split, stage, qa_root, negatives_root=None,
                validation_chunks=VALIDATION_CHUNKS, test_chunks=TEST_CHUNKS):
    # split: "train", "validation" or "test".
    # stage: "pretraining" or "midtraining" (only affects the train split).
    # Validation and test always include hard negatives and keep only
    # questions with all 10 valid negatives, i.e. 11 candidates each, as
    # in the original evaluation (specs/05-evaluation.md).
    validation_chunks = [tuple(c) for c in validation_chunks]
    test_chunks = [tuple(c) for c in test_chunks]
    held_out_chunks = set(validation_chunks) | set(test_chunks)

    qa_chunks = discover_chunks(qa_root, QA_SUFFIXES)
    missing = held_out_chunks - set(qa_chunks)
    if missing:
        raise FileNotFoundError(f"Held-out chunks not found in Q&A store: {sorted(missing)}")

    validation_doc_ids, test_doc_ids = held_out_document_ids(qa_root, validation_chunks, test_chunks)

    if split == "train":
        # Exclude every held-out document, wherever it appears.
        excluded = pa.concat_arrays([validation_doc_ids, test_doc_ids])
        if stage == "pretraining":
            chunks = [c for c in qa_chunks if c not in held_out_chunks]
            return EmbeddingDataset(qa_root, chunks, excluded)
        if stage == "midtraining":
            if negatives_root is None:
                raise ValueError("Mid-training needs negatives_root")
            negative_chunks = discover_chunks(negatives_root, NEGATIVE_SUFFIXES)
            chunks = [c for c in negative_chunks if c not in held_out_chunks]
            return EmbeddingDataset(qa_root, chunks, excluded, negatives_root)
        raise ValueError(f"Unknown stage: {stage}")

    if negatives_root is None:
        raise ValueError(f"The {split} split needs negatives_root for evaluation candidates")
    if split == "validation":
        return EmbeddingDataset(qa_root, validation_chunks, test_doc_ids,
                                negatives_root, min_valid_negatives=NUM_NEGATIVE_SLOTS)
    if split == "test":
        return EmbeddingDataset(qa_root, test_chunks, None,
                                negatives_root, min_valid_negatives=NUM_NEGATIVE_SLOTS)
    raise ValueError(f"Unknown split: {split}")
