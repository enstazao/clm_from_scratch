import hashlib
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.dataset import NUM_NEGATIVE_SLOTS
from src.model import CLM
from src.trainer import apply_model_weights, select_device

# Held-out Q&A evaluation (specs/05-evaluation.md).
# Each question is ranked against its correct answer plus up to K = 10
# hard negatives. The same function serves validation (checkpoint
# selection) and the final test; the caller chooses the dataset split.

NUM_CANDIDATE_SLOTS = NUM_NEGATIVE_SLOTS + 1  # K + 1


def _synchronize(device):
    # GPU work is asynchronous: wait for it so timings are real.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _build_candidates(batch, shuffle_keys):
    # Combine the correct answer (slot 0) with the hard negatives, then
    # shuffle the slots of each question with precomputed random keys.
    #   candidates:    [B, K+1, 4096]
    #   valid:         [B, K+1] bool, False for padded negatives
    #   correct_index: [B] position of the correct answer after shuffling
    actions = batch["actions"]  # [B, 4096]
    hard_negatives = batch["hard_negatives"]  # [B, K, 4096]
    counts = batch["valid_negative_counts"]  # [B]
    batch_size, num_negatives = hard_negatives.shape[:2]
    device = actions.device

    candidates = torch.cat([actions.unsqueeze(1), hard_negatives], dim=1)
    slot_index = torch.arange(num_negatives, device=device)
    valid = torch.cat([
        torch.ones(batch_size, 1, dtype=torch.bool, device=device),  # correct answer
        slot_index.unsqueeze(0) < counts.unsqueeze(1),  # real negatives only
    ], dim=1)

    # permutation[i, j] = original slot placed at position j for question i.
    permutation = torch.argsort(shuffle_keys, dim=1)  # [B, K+1]
    rows = torch.arange(batch_size, device=device).unsqueeze(1)  # [B, 1]
    candidates = candidates[rows, permutation]
    valid = valid[rows, permutation]
    correct_index = (permutation == 0).int().argmax(dim=1)  # where slot 0 went
    return candidates, valid, correct_index


def _evaluate(score_fn, dataset, batch_size, seed, device, method):
    # Shared loop. score_fn(questions [B, 4096], candidates [B, K+1, 4096])
    # returns similarity scores [B, K+1].
    if not dataset.include_negatives:
        raise ValueError("Evaluation needs a dataset with hard negatives")
    start_time = time.perf_counter()

    # One random key per (question, slot), generated once from the seed.
    # Rows are read in a fixed order (shuffle=False), so every model and
    # every batch size sees exactly the same candidate order.
    shuffle_keys = np.random.default_rng(seed).random(
        (dataset.num_samples, NUM_CANDIDATE_SLOTS), dtype=np.float32)

    num_correct, num_questions, num_batches = 0, 0, 0
    random_accuracy_sum, scoring_seconds = 0.0, 0.0
    with torch.no_grad():
        for batch in dataset.iter_batches(batch_size, shuffle=False):
            batch = {key: tensor.to(device, non_blocking=True) for key, tensor in batch.items()}
            current_size = batch["states"].shape[0]
            keys = torch.from_numpy(shuffle_keys[num_questions:num_questions + current_size]).to(device)
            candidates, valid, correct_index = _build_candidates(batch, keys)

            # Time only projection and scoring (Qwen inference is never run).
            _synchronize(device)
            scoring_start = time.perf_counter()
            scores = score_fn(batch["states"], candidates).float()  # [B, K+1]
            masked_scores = scores.masked_fill(~valid, float("-inf"))  # padded slots never win
            predictions = masked_scores.argmax(dim=1)  # ties -> lowest index
            _synchronize(device)
            scoring_seconds += time.perf_counter() - scoring_start

            # Real candidates must have finite scores (checked outside the timing).
            if not torch.isfinite(scores[valid]).all():
                raise FloatingPointError(f"Non-finite score for a valid candidate in batch {num_batches}")

            num_correct += (predictions == correct_index).sum().item()
            # Random baseline: picks one valid candidate uniformly, so its
            # expected accuracy for a question is 1 / number of valid candidates.
            random_accuracy_sum += (1.0 / valid.sum(dim=1).float()).sum().item()
            num_questions += current_size
            num_batches += 1

    if num_questions == 0:
        raise ValueError("The evaluation dataset has no questions")
    if num_questions != dataset.num_samples:
        raise RuntimeError(f"Evaluated {num_questions} questions, expected {dataset.num_samples}")
    return {
        "method": method,
        "accuracy": num_correct / num_questions,
        "num_correct": num_correct,
        "num_questions": num_questions,
        "expected_random_accuracy": random_accuracy_sum / num_questions,
        "num_candidate_slots": NUM_CANDIDATE_SLOTS,
        "candidate_seed": seed,
        "batch_size": batch_size,
        "device": str(device),
        "evaluation_seconds": time.perf_counter() - start_time,
        "scoring_seconds": scoring_seconds,
        "scoring_ms_per_batch": 1000 * scoring_seconds / num_batches,
        "scoring_ms_per_question": 1000 * scoring_seconds / num_questions,
    }


def evaluate_clm(model, dataset, batch_size=512, seed=42):
    # Score candidates with the CLM heads:
    # questions -> state head [B, 512], candidates -> action head [B, K+1, 512].
    parameter = next(model.parameters())
    device, dtype = parameter.device, parameter.dtype

    def clm_scores(questions, candidates):
        projected_questions = model.encode_states(questions.to(dtype))  # [B, 512]
        projected_candidates = model.encode_actions(candidates.to(dtype))  # [B, K+1, 512]
        cosine = torch.einsum("bd,bkd->bk", projected_questions.float(), projected_candidates.float())
        return model.similarity_scale() * cosine  # [B, K+1]

    was_training = model.training
    model.eval()
    try:
        return _evaluate(clm_scores, dataset, batch_size, seed, device, "clm")
    finally:
        model.train(was_training)  # restore the previous mode


def evaluate_raw_cosine(dataset, batch_size=512, seed=42, device=None):
    # Baseline without heads: cosine similarity of raw 4096-d Qwen embeddings.
    device = device or select_device()

    def raw_cosine_scores(questions, candidates):
        questions = F.normalize(questions.float(), dim=-1)  # [B, 4096]
        candidates = F.normalize(candidates.float(), dim=-1)  # [B, K+1, 4096]
        return torch.einsum("bd,bkd->bk", questions, candidates)  # [B, K+1]

    return _evaluate(raw_cosine_scores, dataset, batch_size, seed, device, "raw_qwen_cosine")


def load_clm_checkpoint(checkpoint_path, device=None):
    # Build a CLM from one of our checkpoints (or any file with the same
    # keys). Files without "model_config" get the default architecture;
    # released official checkpoints are not yet verified to load.
    # weights_only=False matches the trainer's format: load trusted files only.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = CLM(**checkpoint.get("model_config", {}))
    apply_model_weights(model, checkpoint)
    return model.to(device or select_device())


def make_validation_fn(validation_dataset, batch_size=512, seed=42):
    # Trainer callback: returns validation top-1 accuracy only.
    # Pass the validation split here, never the test split.
    def validation_fn(model):
        return evaluate_clm(model, validation_dataset, batch_size, seed)["accuracy"]
    return validation_fn


def file_sha256(path):
    # Checkpoint identity for result files.
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_metrics(metrics, path, **run_info):
    # Write metrics plus run details (checkpoint path and hash, dataset
    # revision, split name, configuration) to one JSON file.
    with open(path, "w") as file:
        json.dump({**run_info, **metrics}, file, indent=2)
