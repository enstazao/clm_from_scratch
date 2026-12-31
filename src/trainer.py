import contextlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from src.losses import midtraining_loss, pretraining_loss

# Shared training engine for pre-training and mid-training
# (specs/03-pretraining.md, specs/04-midtraining.md).

# Stage-specific reference values. They fill any setting left as None,
# so mid-training never silently inherits the pre-training values.
STAGE_DEFAULTS = {
    "pretraining": {"max_steps": 30000, "learning_rate": 0.00653, "output_dir": "runs/pretraining"},
    "midtraining": {"max_steps": 1344, "learning_rate": 0.001, "output_dir": "runs/midtraining"},
}

# Settings that may change between an interrupted run and its resumption.
RESUMABLE_SETTINGS = ("output_dir", "max_steps", "log_every", "validate_every",
                      "checkpoint_every", "init_checkpoint")


@dataclass
class TrainingConfig:
    stage: str  # "pretraining" or "midtraining"; required, no default
    max_steps: Optional[int] = None  # None -> STAGE_DEFAULTS
    learning_rate: Optional[float] = None  # None -> STAGE_DEFAULTS
    output_dir: Optional[str] = None  # None -> STAGE_DEFAULTS
    init_checkpoint: Optional[str] = None  # required for mid-training
    batch_size: int = 16384
    weight_decay: float = 0.0
    adam_betas: tuple = (0.9, 0.999)
    adam_eps: float = 1e-8
    grad_clip_norm: float = 1.0
    precision: str = "auto"  # "auto", "fp32", "bf16" or "fp16"
    hard_negative_weight: float = 1.0  # mid-training only
    seed: int = 42
    log_every: int = 10
    validate_every: int = 1000  # 0 disables periodic validation
    checkpoint_every: int = 1000  # 0 disables periodic latest.pt saves

    def __post_init__(self):
        if self.stage not in STAGE_DEFAULTS:
            raise ValueError(f"Unknown stage: {self.stage!r}")
        for name, value in STAGE_DEFAULTS[self.stage].items():
            if getattr(self, name) is None:
                setattr(self, name, value)
        self.adam_betas = tuple(self.adam_betas)  # YAML gives lists

        if self.stage == "midtraining" and not self.init_checkpoint:
            raise ValueError("Mid-training needs init_checkpoint (the best pre-trained checkpoint)")
        for name in ("batch_size", "max_steps", "log_every"):
            value = getattr(self, name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        float_settings = {
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "adam_eps": self.adam_eps,
            "grad_clip_norm": self.grad_clip_norm,
            "hard_negative_weight": self.hard_negative_weight,
            "adam_beta1": self.adam_betas[0],
            "adam_beta2": self.adam_betas[1],
        }
        for name, value in float_settings.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if self.learning_rate <= 0 or self.hard_negative_weight <= 0 or self.grad_clip_norm <= 0:
            raise ValueError("learning_rate, hard_negative_weight and grad_clip_norm must be positive")
        if self.precision not in ("auto", "fp32", "bf16", "fp16"):
            raise ValueError(f"Unknown precision: {self.precision!r}")


def set_seed(seed):
    # Seed every RNG; call before building the model for reproducible init.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model_weights(model, checkpoint_path):
    # Load heads and similarity scale only (e.g. the pre-trained checkpoint
    # at the start of mid-training). Key names mirror the official CLM
    # source code; compatibility with released checkpoint files is not
    # yet verified (specs/02-model.md).
    # weights_only=False is needed for RNG states: load trusted files only.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    apply_model_weights(model, checkpoint)
    return checkpoint


def apply_model_weights(model, checkpoint):
    saved_config = checkpoint.get("model_config")
    if saved_config is not None and saved_config != model.config:
        raise ValueError(f"Model config mismatch: checkpoint {saved_config} != model {model.config}")
    model.state_head.load_state_dict(checkpoint["state_head"])
    model.action_head.load_state_dict(checkpoint["action_head"])
    with torch.no_grad():
        model.logit_scale.copy_(torch.as_tensor(checkpoint["logit_scale"]))


def _rng_states():
    states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_rng_states(states):
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


class Trainer:
    def __init__(self, model, dataset, config, device=None, validation_fn=None):
        # validation_fn(model) -> top-1 accuracy on the validation split.
        # It must never use the test split; final test evaluation is separate.
        if config.stage == "midtraining" and not dataset.include_negatives:
            raise ValueError("Mid-training needs a dataset with hard negatives")

        self.config = config
        self.device = device or select_device()
        self.dataset = dataset
        self.validation_fn = validation_fn
        self._setup_precision()

        # Rejects invalid batch sizes and empty datasets before training starts.
        self.batches_per_epoch = dataset.num_batches(config.batch_size)
        if self.batches_per_epoch == 0:
            raise ValueError("The training dataset has no eligible samples")

        # Mid-training starts from the pre-trained heads and similarity scale.
        if config.init_checkpoint:
            init = load_model_weights(model, config.init_checkpoint)
            init_stage = init.get("training_config", {}).get("stage")
            if config.stage == "midtraining" and init_stage not in (None, "pretraining"):
                raise ValueError(f"init_checkpoint comes from stage {init_stage!r}, expected 'pretraining'")
        self.model = model.to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            betas=config.adam_betas,
            eps=config.adam_eps,
            weight_decay=config.weight_decay,
        )
        # Loss scaling is only needed for FP16; a disabled scaler is a no-op.
        self.use_fp16 = self.autocast_dtype == torch.float16
        self.grad_scaler = torch.amp.GradScaler("cuda", enabled=self.use_fp16)

        # Training progress, saved in checkpoints for exact resumption.
        self.epoch = 0
        self.next_batch_index = 0  # next batch within the current epoch
        self.global_step = 0
        self.samples_processed = 0
        self.skipped_steps = 0  # FP16 overflow steps skipped by the scaler
        self.best_validation_accuracy = None
        self.elapsed_seconds = 0.0
        self.epoch_start_seconds = 0.0  # elapsed_seconds when the epoch began
        self._resumed = False
        self._last_validated_step = None

        self.checkpoint_dir = os.path.join(config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.metrics_path = os.path.join(config.output_dir, "metrics.jsonl")

    # ------------------------------------------------------------------
    # Precision
    # ------------------------------------------------------------------

    def _setup_precision(self):
        precision = self.config.precision
        is_cuda = self.device.type == "cuda"
        if precision == "auto":
            # Best supported mode: BF16 on recent GPUs, FP16 on older GPUs,
            # FP32 on CPU and MPS.
            if not is_cuda:
                precision = "fp32"
            else:
                # Native BF16 needs compute capability >= 8.0 (Ampere or newer).
                # is_bf16_supported() can also report emulated support, which
                # is slow, so older GPUs (e.g. Quadro RTX 6000, 7.5) use FP16.
                major_capability, _ = torch.cuda.get_device_capability(self.device)
                precision = "bf16" if major_capability >= 8 else "fp16"
        if precision in ("bf16", "fp16") and not is_cuda:
            raise ValueError(f"{precision} mixed precision needs a CUDA GPU; "
                             f"use precision='fp32' on {self.device.type}")
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("This GPU does not support BF16; use precision='fp16' or 'fp32'")

        self.precision = precision  # resolved value, saved in checkpoints
        self.autocast_dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
        if self.autocast_dtype is not None:
            # Similarity matmuls stay FP32 but may use TF32 tensor cores.
            # This keeps logits in FP32 (BF16 output would round a logit of
            # ~100 to steps of 0.5) while still using fast matmul hardware.
            torch.backends.cuda.matmul.allow_tf32 = True

    def _autocast(self):
        if self.autocast_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    # ------------------------------------------------------------------
    # One training step
    # ------------------------------------------------------------------

    def _move_batch(self, batch):
        # Embeddings are stored as float16. In FP32 mode convert them;
        # under autocast the Linear layers cast them as needed.
        moved = {}
        for key, tensor in batch.items():
            tensor = tensor.to(self.device, non_blocking=True)
            if tensor.is_floating_point() and self.autocast_dtype is None:
                tensor = tensor.float()
            moved[key] = tensor
        return moved

    def compute_loss(self, batch):
        # The projection heads run under autocast (BF16/FP16 matmuls).
        with self._autocast():
            projected_states = self.model.encode_states(batch["states"])  # [B, 512]
            projected_actions = self.model.encode_actions(batch["actions"])  # [B, 512]
            if self.config.stage == "midtraining":
                # Hard negatives use the same action head: [B, K, 4096] -> [B, K, 512].
                projected_negatives = self.model.encode_actions(batch["hard_negatives"])

        # Scores in FP32 (TF32 matmul on CUDA mixed precision); the loss
        # functions also reduce in FP32.
        scale = self.model.similarity_scale()
        projected_states = projected_states.float()
        # In-batch similarity matrix: entry (i, j) = scale * <state_i, action_j>.
        similarity = scale * (projected_states @ projected_actions.float().t())  # [B, B]

        if self.config.stage == "pretraining":
            return pretraining_loss(similarity, batch["doc_ids"])

        # Each state against its own K hard negatives: [B, K].
        hard_negative_logits = scale * torch.einsum(
            "bd,bkd->bk", projected_states, projected_negatives.float())
        return midtraining_loss(
            similarity,
            hard_negative_logits,
            batch["valid_negative_counts"],
            batch["doc_ids"],
            self.config.hard_negative_weight,
        )

    def train_step(self, batch):
        batch = self._move_batch(batch)
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.compute_loss(batch)

        # Stop before any update if the forward pass produced inf/NaN.
        loss_value = loss.item()  # one GPU sync per step; negligible at this batch size
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Non-finite loss {loss_value} at step {self.global_step + 1}")

        # Backward with optional FP16 loss scaling. Gradients are unscaled
        # before clipping so the threshold applies to the true gradients.
        self.grad_scaler.scale(loss).backward()
        self.grad_scaler.unscale_(self.optimizer)
        # In FP16, inf gradients are expected occasionally: the scaler skips
        # that update and lowers the scale. Otherwise they are an error.
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.grad_clip_norm,
            error_if_nonfinite=not self.use_fp16)

        scale_before = self.grad_scaler.get_scale()
        self.grad_scaler.step(self.optimizer)
        self.grad_scaler.update()
        skipped = self.use_fp16 and self.grad_scaler.get_scale() < scale_before
        return loss_value, grad_norm.detach(), skipped

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self):
        config = self.config
        if not self._resumed and os.listdir(self.checkpoint_dir):
            raise FileExistsError(f"{self.checkpoint_dir} already has checkpoints; "
                                  "resume from latest.pt or use a new output_dir")
        self.model.train()
        progress = tqdm(total=config.max_steps, initial=self.global_step, desc=config.stage)
        run_start = time.time()
        elapsed_at_start = self.elapsed_seconds

        # Per-log-interval counters for mean loss and throughput. Time spent
        # in validation and checkpointing is excluded from throughput.
        interval_start, interval_overhead = time.time(), 0.0
        interval_samples, interval_steps, interval_loss = 0, 0, 0.0

        while self.global_step < config.max_steps:
            # A checkpoint saved on an epoch's last step (e.g. best.pt) has
            # next_batch_index == batches_per_epoch: start the next epoch.
            if self.next_batch_index >= self.batches_per_epoch:
                self._finish_epoch()
            batches = self.dataset.iter_batches(
                config.batch_size, seed=config.seed, epoch=self.epoch,
                shuffle=True, start_batch=self.next_batch_index)

            for batch in batches:
                num_samples = batch["states"].shape[0]  # last batch may be smaller
                loss_value, grad_norm, skipped = self.train_step(batch)
                self.global_step += 1
                self.next_batch_index += 1
                self.samples_processed += num_samples
                self.skipped_steps += int(skipped)
                self.elapsed_seconds = elapsed_at_start + time.time() - run_start
                interval_samples += num_samples
                interval_steps += 1
                interval_loss += loss_value
                progress.update(1)

                if self.global_step % config.log_every == 0:
                    # train_step synchronized with the GPU, so wall time is accurate.
                    training_seconds = time.time() - interval_start - interval_overhead
                    self._log({
                        "event": "train",
                        "epoch": self.epoch,
                        "step": self.global_step,
                        "loss": interval_loss / interval_steps,
                        "grad_norm": grad_norm.item(),
                        "learning_rate": self.optimizer.param_groups[0]["lr"],
                        "similarity_scale": self.model.similarity_scale().item(),
                        "samples_processed": self.samples_processed,
                        "samples_per_second": interval_samples / max(training_seconds, 1e-9),
                        "skipped_steps": self.skipped_steps,
                        "elapsed_seconds": self.elapsed_seconds,
                    })
                    progress.set_postfix(loss=f"{interval_loss / interval_steps:.4f}")
                    interval_start, interval_overhead = time.time(), 0.0
                    interval_samples, interval_steps, interval_loss = 0, 0, 0.0

                overhead_start = time.time()
                if config.validate_every and self.global_step % config.validate_every == 0:
                    self.validate()
                if config.checkpoint_every and self.global_step % config.checkpoint_every == 0:
                    self.save_checkpoint("latest.pt")
                epoch_finished = self.next_batch_index >= self.batches_per_epoch
                if epoch_finished:
                    self._finish_epoch()
                interval_overhead += time.time() - overhead_start

                if epoch_finished or self.global_step >= config.max_steps:
                    break

        progress.close()
        # Final validation (unless the last step already ran it) and checkpoints.
        if self._last_validated_step != self.global_step:
            self.validate()
        self.save_checkpoint("final.pt")
        self.save_checkpoint("latest.pt")
        self._log({
            "event": "training_end",
            "epoch": self.epoch,
            "step": self.global_step,
            "samples_processed": self.samples_processed,
            "skipped_steps": self.skipped_steps,
            "best_validation_accuracy": self.best_validation_accuracy,
            "total_training_seconds": self.elapsed_seconds,
        })

    def _finish_epoch(self):
        completed_epoch = self.epoch
        self._log({
            "event": "epoch_end",
            "epoch": completed_epoch,
            "step": self.global_step,
            "samples_processed": self.samples_processed,
            "epoch_seconds": self.elapsed_seconds - self.epoch_start_seconds,
            "elapsed_seconds": self.elapsed_seconds,
        })
        # Advance before saving so a resume starts at the next epoch.
        self.epoch += 1
        self.next_batch_index = 0
        self.epoch_start_seconds = self.elapsed_seconds
        self.save_checkpoint(f"epoch_{completed_epoch:03d}.pt")
        self.save_checkpoint("latest.pt")

    # ------------------------------------------------------------------
    # Validation and logging
    # ------------------------------------------------------------------

    def validate(self):
        if self.validation_fn is None:
            return None
        self.model.eval()
        try:
            with torch.no_grad():
                accuracy = float(self.validation_fn(self.model))
        finally:
            self.model.train()  # restore training mode even if validation fails
        if not math.isfinite(accuracy):
            raise ValueError(f"Non-finite validation accuracy {accuracy} at step {self.global_step}")
        self._last_validated_step = self.global_step

        is_best = self.best_validation_accuracy is None or accuracy > self.best_validation_accuracy
        if is_best:
            self.best_validation_accuracy = accuracy
            self.save_checkpoint("best.pt")
        self._log({
            "event": "validation",
            "epoch": self.epoch,
            "step": self.global_step,
            "validation_accuracy": accuracy,
            "is_best": is_best,
        })
        return accuracy

    def _log(self, record):
        with open(self.metrics_path, "a") as metrics_file:
            metrics_file.write(json.dumps(record) + "\n")

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, filename):
        checkpoint = {
            # Model: heads, similarity scale and architecture configuration.
            "state_head": self.model.state_head.state_dict(),
            "action_head": self.model.action_head.state_dict(),
            "logit_scale": self.model.logit_scale.detach().cpu(),
            "model_config": self.model.config,
            # Run settings and optimization state.
            "training_config": asdict(self.config),
            "precision": self.precision,
            "dataset_num_samples": self.dataset.num_samples,
            "optimizer": self.optimizer.state_dict(),
            "grad_scaler": self.grad_scaler.state_dict(),
            # Progress.
            "epoch": self.epoch,
            "next_batch_index": self.next_batch_index,
            "global_step": self.global_step,
            "samples_processed": self.samples_processed,
            "skipped_steps": self.skipped_steps,
            "best_validation_accuracy": self.best_validation_accuracy,
            "elapsed_seconds": self.elapsed_seconds,
            "epoch_start_seconds": self.epoch_start_seconds,
            "rng_states": _rng_states(),
        }
        path = os.path.join(self.checkpoint_dir, filename)
        # Write to a temporary file first so an interruption never leaves
        # a half-written checkpoint in place.
        temporary_path = path + ".tmp"
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, path)
        return path

    def _check_resume_compatibility(self, checkpoint):
        # Resuming must continue the same experiment: same stage, data,
        # model and optimization settings. Only RESUMABLE_SETTINGS may differ.
        saved = checkpoint["training_config"]
        current = asdict(self.config)
        mismatches = [
            f"{name}: checkpoint={saved.get(name)!r}, current={value!r}"
            for name, value in current.items()
            if name not in RESUMABLE_SETTINGS and saved.get(name) != value
        ]
        if checkpoint["precision"] != self.precision:
            mismatches.append(f"precision: checkpoint={checkpoint['precision']!r}, current={self.precision!r}")
        if checkpoint["dataset_num_samples"] != self.dataset.num_samples:
            mismatches.append(f"dataset_num_samples: checkpoint={checkpoint['dataset_num_samples']}, "
                              f"current={self.dataset.num_samples}")
        if mismatches:
            raise ValueError("Cannot resume, configuration differs:\n" + "\n".join(mismatches))

    def resume(self, checkpoint_path):
        # Restore everything needed to continue an interrupted run.
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self._check_resume_compatibility(checkpoint)
        apply_model_weights(self.model, checkpoint)  # also checks model_config
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.grad_scaler.load_state_dict(checkpoint["grad_scaler"])
        self.epoch = checkpoint["epoch"]
        self.next_batch_index = checkpoint["next_batch_index"]
        self.global_step = checkpoint["global_step"]
        self.samples_processed = checkpoint["samples_processed"]
        self.skipped_steps = checkpoint["skipped_steps"]
        self.best_validation_accuracy = checkpoint["best_validation_accuracy"]
        self.elapsed_seconds = checkpoint["elapsed_seconds"]
        self.epoch_start_seconds = checkpoint["epoch_start_seconds"]
        _restore_rng_states(checkpoint["rng_states"])
        self._resumed = True
