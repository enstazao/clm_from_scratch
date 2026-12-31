# Unit tests for src/trainer.py: tiny heads, synthetic data, CPU, FP32.

import os

import torch

from src.dataset import EMBEDDING_DIM, EmbeddingDataset
from src.model import CLM
from src.trainer import Trainer, TrainingConfig, load_model_weights, set_seed

TRAIN_CHUNKS = [("shard_00", 0), ("shard_00", 1)]  # 12 pairs -> 3 batches of 4
CPU = torch.device("cpu")


def make_model(seed=0):
    set_seed(seed)
    return CLM(input_dim=EMBEDDING_DIM, hidden_dim=16, output_dim=8)


def make_config(output_dir, stage="pretraining", max_steps=2, **overrides):
    return TrainingConfig(stage=stage, output_dir=str(output_dir), max_steps=max_steps,
                          batch_size=4, precision="fp32", log_every=1,
                          validate_every=0, checkpoint_every=0, **overrides)


def make_dataset(synthetic_data, with_negatives=False):
    negatives_root = synthetic_data["negatives_root"] if with_negatives else None
    return EmbeddingDataset(synthetic_data["qa_root"], TRAIN_CHUNKS, negatives_root=negatives_root)


def head_state(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def assert_same_weights(first, second):
    assert first.keys() == second.keys()
    for key in first:
        assert torch.allclose(first[key], second[key], atol=1e-6), key


def test_pretraining_updates_weights(synthetic_data, tmp_path):
    model = make_model()
    before = head_state(model)
    trainer = Trainer(model, make_dataset(synthetic_data), make_config(tmp_path / "run"), device=CPU)
    trainer.train()

    assert trainer.global_step == 2
    changed = [key for key in before if not torch.equal(before[key], model.state_dict()[key])]
    assert any(key.startswith("state_head.") for key in changed)
    assert any(key.startswith("action_head.") for key in changed)
    assert os.path.exists(tmp_path / "run" / "checkpoints" / "final.pt")
    assert os.path.exists(tmp_path / "run" / "metrics.jsonl")


def test_midtraining_initializes_from_pretrained_weights(synthetic_data, tmp_path):
    # Pre-train briefly, then start mid-training from that checkpoint.
    pretrained = make_model(seed=0)
    Trainer(pretrained, make_dataset(synthetic_data), make_config(tmp_path / "pre"), device=CPU).train()
    pretrained_checkpoint = str(tmp_path / "pre" / "checkpoints" / "final.pt")

    fresh = make_model(seed=123)  # different initial weights
    mid_config = make_config(tmp_path / "mid", stage="midtraining", max_steps=1,
                             init_checkpoint=pretrained_checkpoint)
    trainer = Trainer(fresh, make_dataset(synthetic_data, with_negatives=True), mid_config, device=CPU)

    # Heads and logit_scale now equal the pre-trained ones.
    assert_same_weights(head_state(fresh), head_state(pretrained))
    assert mid_config.learning_rate == 0.001  # mid-training default, not pre-training's

    trainer.train()  # one finite mid-training step with hard negatives
    assert trainer.global_step == 1


def test_checkpoint_saving_and_loading(synthetic_data, tmp_path):
    model = make_model()
    trainer = Trainer(model, make_dataset(synthetic_data), make_config(tmp_path / "run"), device=CPU)
    trainer.train()
    path = trainer.save_checkpoint("manual.pt")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("state_head", "action_head", "logit_scale", "model_config", "optimizer",
                "epoch", "next_batch_index", "global_step", "rng_states"):
        assert key in checkpoint
    assert checkpoint["global_step"] == 2

    reloaded = CLM(**checkpoint["model_config"])
    load_model_weights(reloaded, path)
    assert_same_weights(head_state(reloaded), head_state(model))


def test_training_resumes_from_checkpoint(synthetic_data, tmp_path):
    # Reference: 4 uninterrupted steps (crosses the 3-batch epoch boundary).
    reference = make_model()
    Trainer(reference, make_dataset(synthetic_data), make_config(tmp_path / "full", max_steps=4),
            device=CPU).train()

    # Interrupted: 2 steps, then a new trainer resumes from latest.pt to step 4.
    first = make_model()
    Trainer(first, make_dataset(synthetic_data), make_config(tmp_path / "split", max_steps=2),
            device=CPU).train()

    resumed_model = make_model(seed=999)  # weights come from the checkpoint
    resumed = Trainer(resumed_model, make_dataset(synthetic_data),
                      make_config(tmp_path / "split", max_steps=4), device=CPU)
    resumed.resume(str(tmp_path / "split" / "checkpoints" / "latest.pt"))
    assert resumed.global_step == 2
    resumed.train()

    assert resumed.global_step == 4
    assert resumed.epoch == 1 and resumed.next_batch_index == 1
    assert_same_weights(head_state(resumed_model), head_state(reference))
