"""Shared entry point for CLM pre-training and mid-training.

Usage:
    python scripts/train.py --config configs/pretrain.yaml
    python scripts/train.py --config configs/midtrain.yaml
    python scripts/train.py --config configs/pretrain.yaml \
        --resume runs/pretraining/checkpoints/latest.pt

Only precomputed embeddings are used: Qwen3-8B and its tokenizer are
never loaded. Only the train and validation splits are built here; the
test split is reserved for final evaluation.
"""

import argparse
import glob
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone

import torch
import yaml

# Make `src` and `scripts` importable when run from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.download_data import (  # noqa: E402
    DATASETS,
    check_chunk_structure,
    check_file_sizes,
    manifest_path,
    verify_local_files,
)
from src.dataset import CHUNK_FILE_PATTERN, build_split  # noqa: E402
from src.evaluation import file_sha256, make_validation_fn  # noqa: E402
from src.model import CLM  # noqa: E402
from src.trainer import Trainer, TrainingConfig, select_device, set_seed  # noqa: E402

CONFIG_SECTIONS = ("model", "data", "training", "evaluation")
RUN_INFO_NAME = "run_info.json"
# run_info fields that must be identical when resuming. The trainer
# separately checks the training configuration and dataset size.
RESUME_IDENTITY_FIELDS = ("model_config", "data_config", "evaluation_config", "datasets", "dataset_sizes",
                          "init_checkpoint_sha256")


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_config(path):
    with open(path) as file:
        config = yaml.safe_load(file)
    missing = [section for section in CONFIG_SECTIONS if section not in (config or {})]
    if missing:
        raise SystemExit(f"{path}: missing config sections {missing}")
    return config


# ---------------------------------------------------------------------------
# Dataset verification
# ---------------------------------------------------------------------------

def find_unexpected_chunk_files(manifest, local_dir):
    # Chunk files on disk that the manifest does not list (e.g. copied in
    # from another revision). build_split would otherwise train on them.
    expected_paths = {entry["path"] for entry in manifest["files"]}
    unexpected = []
    for path in glob.glob(os.path.join(local_dir, "shard_*", "chunk_*")):
        relative_path = os.path.relpath(path, local_dir).replace(os.sep, "/")
        if CHUNK_FILE_PATTERN.search(relative_path) and relative_path not in expected_paths:
            unexpected.append(relative_path)
    return sorted(unexpected)


def verify_dataset(local_dir, dataset_name):
    # Check the download manifest written by scripts/download_data.py:
    # the expected dataset and repository, complete repository structure,
    # every expected file present with its expected size, and no extra
    # chunk files. Returns the dataset's identity.
    path = manifest_path(local_dir)
    if not os.path.exists(path):
        raise SystemExit(f"No manifest at {path}; run scripts/download_data.py first")
    with open(path) as file:
        manifest = json.load(file)

    expected_repo_id = DATASETS[dataset_name]["repo_id"]
    if manifest.get("dataset") != dataset_name or manifest.get("repo_id") != expected_repo_id:
        raise SystemExit(f"{path} is for dataset {manifest.get('dataset')!r} "
                         f"({manifest.get('repo_id')}), expected {dataset_name!r} ({expected_repo_id})")

    unexpected = find_unexpected_chunk_files(manifest, local_dir)
    if unexpected:
        raise SystemExit(f"Chunk files in {local_dir} not listed in its manifest:\n  " + "\n  ".join(unexpected))

    check_file_sizes(manifest, path)
    problems, num_chunks = check_chunk_structure(manifest)
    missing_files, missing_chunks = verify_local_files(manifest, local_dir)
    if problems or missing_files or not manifest.get("complete"):
        details = problems + [f"{len(missing_files)} files missing or wrong size in chunks: {missing_chunks}"]
        raise SystemExit(f"Dataset in {local_dir} is incomplete:\n  " + "\n  ".join(details))

    return {
        "repo_id": manifest["repo_id"],
        "revision": manifest["revision"],
        "path": local_dir,
        "num_chunks": num_chunks,
        "num_files": len(manifest["files"]),
    }


# ---------------------------------------------------------------------------
# Run record
# ---------------------------------------------------------------------------

def build_run_info(args, config, model, training_config, trainer, datasets, train_dataset, validation_dataset):
    # Everything needed to identify and reproduce this run.
    batches_per_epoch = trainer.batches_per_epoch
    init_checkpoint = training_config.init_checkpoint
    return {
        "created_at": now_iso(),
        "config_path": os.path.abspath(args.config),
        "model_config": model.config,
        "data_config": config["data"],
        "training_config": asdict(training_config),
        "evaluation_config": config["evaluation"],
        "datasets": datasets,  # repo ids and pinned revisions
        "dataset_sizes": {
            "train_samples": train_dataset.num_samples,
            "train_chunks": len(train_dataset.chunks),
            "validation_samples": validation_dataset.num_samples,
            "validation_chunks": len(validation_dataset.chunks),
        },
        "batches_per_epoch": batches_per_epoch,
        "estimated_epochs": training_config.max_steps / batches_per_epoch,
        "init_checkpoint_sha256": file_sha256(init_checkpoint) if init_checkpoint else None,
        "device": str(trainer.device),
        "precision": trainer.precision,
        "torch_version": torch.__version__,
        "resumed_at": [],
    }


def write_json(data, path):
    # Atomic write so an interruption never leaves a partial file.
    temporary_path = path + ".tmp"
    with open(temporary_path, "w") as file:
        json.dump(data, file, indent=2)
    os.replace(temporary_path, path)


def check_resume_identity(saved_info, current_info):
    # Resuming must use the same model, data, splits, evaluation protocol
    # and dataset revisions as the original run.
    mismatches = [
        f"{field}:\n    saved:   {saved_info.get(field)}\n    current: {current_info[field]}"
        for field in RESUME_IDENTITY_FIELDS
        if saved_info.get(field) != current_info[field]
    ]
    if mismatches:
        raise SystemExit("Cannot resume, run identity differs:\n  " + "\n  ".join(mismatches))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file, e.g. configs/pretrain.yaml")
    parser.add_argument("--resume", help="checkpoint to resume from, e.g. <output_dir>/checkpoints/latest.pt")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    data_config = config["data"]

    # 1. Settings. TrainingConfig fills stage defaults and validates values.
    training_config = TrainingConfig(**config["training"])
    if training_config.init_checkpoint and not os.path.isfile(training_config.init_checkpoint):
        raise SystemExit(f"init_checkpoint not found: {training_config.init_checkpoint}")
    if args.resume and not os.path.isfile(args.resume):
        raise SystemExit(f"Resume checkpoint not found: {args.resume}")

    run_info_path = os.path.join(training_config.output_dir, RUN_INFO_NAME)
    checkpoint_dir = os.path.join(training_config.output_dir, "checkpoints")
    if not args.resume and os.path.isdir(checkpoint_dir) and os.listdir(checkpoint_dir):
        raise SystemExit(f"{checkpoint_dir} already has checkpoints; use --resume or a new output_dir")

    # 2. Both datasets must be fully downloaded: the Q&A store for training,
    #    the hard-negative store for mid-training and validation candidates.
    datasets = {
        "pretraining": verify_dataset(data_config["qa_root"], "pretraining"),
        "midtraining": verify_dataset(data_config["negatives_root"], "midtraining"),
    }

    # 3. Seed before building the model so initialization is reproducible.
    set_seed(training_config.seed)
    model = CLM(**config["model"])

    # 4. Train and validation splits only; the test split is never built here.
    #    Held-out document ids are excluded from the train split.
    split_args = {
        "stage": training_config.stage,
        "qa_root": data_config["qa_root"],
        "negatives_root": data_config["negatives_root"],
        "validation_chunks": data_config["validation_chunks"],
        "test_chunks": data_config["test_chunks"],
    }
    train_dataset = build_split("train", **split_args)
    validation_dataset = build_split("validation", **split_args)
    validation_fn = make_validation_fn(validation_dataset, **config["evaluation"])

    # 5. Trainer (loads init_checkpoint for mid-training).
    trainer = Trainer(model, train_dataset, training_config,
                      device=select_device(), validation_fn=validation_fn)
    run_info = build_run_info(args, config, model, training_config, trainer,
                              datasets, train_dataset, validation_dataset)

    # 6. Fresh run: record the run. Resume: verify identity, then restore state.
    if args.resume:
        if not os.path.exists(run_info_path):
            raise SystemExit(f"No {RUN_INFO_NAME} in {training_config.output_dir}; cannot verify resume")
        with open(run_info_path) as file:
            saved_info = json.load(file)
        check_resume_identity(saved_info, run_info)
        trainer.resume(args.resume)  # also checks training config and dataset size
        saved_info["resumed_at"].append({"time": now_iso(), "checkpoint": os.path.abspath(args.resume),
                                         "global_step": trainer.global_step,
                                         "training_config": asdict(training_config)})
        write_json(saved_info, run_info_path)
    else:
        write_json(run_info, run_info_path)

    print(f"Stage: {training_config.stage} | device: {trainer.device} | precision: {trainer.precision}")
    print(f"Train samples: {train_dataset.num_samples:,} | validation samples: {validation_dataset.num_samples:,}")
    print(f"Batches per epoch: {run_info['batches_per_epoch']:,} | "
          f"estimated epochs: {run_info['estimated_epochs']:.2f} | starting at step {trainer.global_step}")

    # 7. Train with the shared engine.
    trainer.train()
    print(f"Done. Best validation accuracy: {trainer.best_validation_accuracy}")


if __name__ == "__main__":
    main()
