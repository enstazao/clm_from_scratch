import json
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.deepswe import (DeepSWESteps, FinetuneConfig, best_of_n, epoch_batches, evaluate_best_of_n,
                         final_window_mean, finetune, group_codes, load_steps, load_task_split,
                         within_task_top1)
from src.losses import pretraining_loss
from src.model import CLM

DIM = 16  # small embedding width for synthetic data


def tiny_model():
    torch.manual_seed(0)
    return CLM(input_dim=DIM, hidden_dim=8, output_dim=4)


def make_steps(rows):
    """rows: list of (trajectory, task, step_idx, reward)."""
    generator = torch.Generator().manual_seed(0)
    n = len(rows)
    return DeepSWESteps(states=torch.randn(n, DIM, generator=generator).half(),
                        actions=torch.randn(n, DIM, generator=generator).half(),
                        trajectory_ids=[r[0] for r in rows], task_ids=[r[1] for r in rows],
                        step_idx=[r[2] for r in rows], rewards=[r[3] for r in rows])


def write_parquet(path, rows):
    embeddings = pa.FixedSizeListArray.from_arrays(
        pa.array(np.arange(len(rows) * DIM, dtype=np.float16)), DIM)
    table = pa.table({"trajectory_id": [r[0] for r in rows], "step_idx": [r[2] for r in rows],
                      "task_id": [r[1] for r in rows], "reward": [float(r[3]) for r in rows],
                      "state_embedding": embeddings, "action_embedding": embeddings})
    pq.write_table(table, path)


# --- data -------------------------------------------------------------------

def test_load_steps_keeps_only_requested_tasks(tmp_path):
    write_parquet(tmp_path / "a.parquet", [("t1", "keep", 0, 1), ("t2", "drop", 0, 1), ("t1", "keep", 1, 1)])
    write_parquet(tmp_path / "b.parquet", [("t3", "drop", 0, 0), ("t4", "keep", 0, 0)])
    steps = load_steps([tmp_path / "a.parquet", tmp_path / "b.parquet"], {"keep"}, embedding_dim=DIM)
    assert steps.task_ids == ["keep", "keep", "keep"]
    assert steps.trajectory_ids == ["t1", "t1", "t4"]
    assert steps.states.shape == (3, DIM) and steps.states.dtype == torch.float16
    # Rows keep their file order: rows 0 and 2 of a.parquet, then row 1 of b.parquet.
    assert steps.states[1, 0].item() == 2 * DIM


def test_task_split_rejects_overlap(tmp_path):
    split = {"train_tasks": ["a", "b"], "val_tasks": ["c"], "holdout": ["b"]}
    (tmp_path / "task_split.json").write_text(json.dumps(split))
    (tmp_path / "heldout_tasks.json").write_text(json.dumps(["b"]))
    with pytest.raises(ValueError, match="overlap"):
        load_task_split(tmp_path)


def test_task_split_requires_matching_heldout_file(tmp_path):
    split = {"train_tasks": ["a"], "val_tasks": ["c"], "holdout": ["d"]}
    (tmp_path / "task_split.json").write_text(json.dumps(split))
    (tmp_path / "heldout_tasks.json").write_text(json.dumps(["e"]))
    with pytest.raises(ValueError, match="differs"):
        load_task_split(tmp_path)


# --- loss group mask ----------------------------------------------------------

def test_group_codes_match_task_and_step():
    steps = make_steps([("t1", "A", 0, 1), ("t2", "A", 0, 1), ("t3", "A", 1, 1), ("t4", "B", 0, 1)])
    codes = group_codes(steps).tolist()
    assert codes[0] == codes[1]            # same task, same step: one group
    assert len({codes[0], codes[2], codes[3]}) == 3


def test_same_group_pairs_do_not_change_the_loss():
    # Row 0 and row 1 share a group: their mutual logits are masked, so
    # changing them leaves the loss unchanged.
    codes = torch.tensor([0, 0, 1])
    similarity = torch.randn(3, 3)
    changed = similarity.clone()
    changed[0, 1] = changed[1, 0] = 50.0
    assert torch.allclose(pretraining_loss(similarity, codes), pretraining_loss(changed, codes))


# --- aggregation and best-of-n -----------------------------------------------

def test_final_window_mean():
    assert final_window_mean([1.0, 2.0, 3.0, 4.0], window=2) == 3.5
    assert final_window_mean([1.0, 3.0], window=12) == 2.0  # shorter than the window
    with pytest.raises(ValueError):
        final_window_mean([], window=12)


def test_best_of_n_picks_top_score():
    result = best_of_n([(0.9, 1), (0.1, 0), (0.2, 0), (0.3, 0)], n=4)
    assert result["selected"] == 1.0
    assert result["random"] == 0.25
    assert result["oracle"] == 1.0


def test_best_of_n_splits_ties_uniformly():
    result = best_of_n([(0.5, 1), (0.5, 0), (0.1, 1), (0.1, 0)], n=4)
    assert result["selected"] == 0.5


def test_best_of_n_subsets_when_n_is_smaller():
    # n=1 is a random pick: expected success = pass rate.
    assert best_of_n([(0.9, 1), (0.1, 0), (0.2, 0)], n=1)["selected"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        best_of_n([(0.1, 1)], n=2)


def test_evaluate_best_of_n_orders_steps_and_keeps_short_groups():
    rows = [("a1", "A", 1, 1), ("a1", "A", 0, 1), ("a2", "A", 0, 0),  # task A: 2 rollouts, mixed
            ("b1", "B", 0, 0), ("b2", "B", 0, 0), ("b3", "B", 0, 0)]  # task B: all fail
    result = evaluate_best_of_n(tiny_model(), make_steps(rows), torch.device("cpu"), n=4, window=12)
    assert result["num_tasks"] == 2 and result["num_rollouts"] == 5
    assert result["mixed_tasks"] == 1
    assert result["random_pick"] == pytest.approx((0.5 + 0.0) / 2)
    assert result["oracle"] == pytest.approx(0.5)
    assert 0.0 <= result["success_rate"] <= 0.5


# --- validation metric and fine-tuning ---------------------------------------

def test_within_task_top1_is_one_for_identical_states_and_actions():
    model = tiny_model()
    steps = make_steps([(f"t{i}", "A", i, 1) for i in range(6)])
    # Make the action head an exact copy of the state head and the actions
    # equal to the states: every true pair has cosine 1, the maximum.
    model.action_head.load_state_dict(model.state_head.state_dict())
    steps.actions = steps.states.clone()
    assert within_task_top1(model, steps, torch.device("cpu")) == 1.0


def test_epoch_batches_drop_single_sample_batch():
    batches = epoch_batches(5, 2, torch.Generator().manual_seed(0))
    assert [len(b) for b in batches] == [2, 2]  # the last batch of size 1 is dropped


def test_finetune_writes_checkpoints_and_metrics(tmp_path):
    train = make_steps([(f"t{i}", f"task{i % 3}", i, 1) for i in range(24)])
    validation = make_steps([(f"v{i}", "vtask", i, 1) for i in range(8)])
    config = FinetuneConfig(output_dir=str(tmp_path / "run"), batch_size=8, epochs=2, patience=5)
    summary = finetune(tiny_model(), train, validation, config, torch.device("cpu"), log=lambda _: None)
    assert (tmp_path / "run" / "checkpoints" / "best.pt").exists()
    assert (tmp_path / "run" / "checkpoints" / "final.pt").exists()
    events = [json.loads(line)["event"] for line in open(tmp_path / "run" / "metrics.jsonl")]
    assert events == ["validation", "validation", "validation", "training_end"]
    assert summary["epochs_run"] == 2
    checkpoint = torch.load(tmp_path / "run" / "checkpoints" / "best.pt", weights_only=False)
    assert {"state_head", "action_head", "logit_scale", "model_config"} <= set(checkpoint)
    with pytest.raises(FileExistsError):  # never append to an old run
        finetune(tiny_model(), train, validation, config, torch.device("cpu"), log=lambda _: None)


def test_official_learning_rate_rule():
    assert FinetuneConfig().peak_learning_rate(1536) == pytest.approx(
        2e-3 * math.sqrt(1024 / 1536) * math.sqrt(512 / 1024))
