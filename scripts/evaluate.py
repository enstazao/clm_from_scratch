"""Final held-out Q&A test evaluation of a saved CLM checkpoint.

Usage:
    python scripts/evaluate.py --config configs/pretrain.yaml \
        --checkpoint runs/pretraining/checkpoints/best.pt \
        --output results/pretraining_test.json
    python scripts/evaluate.py --config configs/midtrain.yaml \
        --checkpoint runs/midtraining/checkpoints/best.pt \
        --output results/midtraining_test.json

Both stages use the same protocol (specs/05-evaluation.md): the same
test chunks, candidates, candidate seed and batch size. Test results are
for final reporting only; never use them to select checkpoints or tune.
"""

import argparse
import json
import os
import sys

import torch

# Make `src` and `scripts` importable when run from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train import RUN_INFO_NAME, load_config, now_iso, verify_dataset  # noqa: E402
from src.dataset import build_split  # noqa: E402
from src.evaluation import evaluate_clm, file_sha256, save_metrics  # noqa: E402
from src.model import CLM  # noqa: E402
from src.trainer import apply_model_weights, select_device  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML file used for training")
    parser.add_argument("--checkpoint", required=True, help="saved CLM checkpoint, e.g. best.pt")
    parser.add_argument("--output", required=True, help="JSON results file to create")
    return parser.parse_args()


def load_model(checkpoint_path, model_config, device):
    # Build CLM from the config, then load the checkpoint's heads and
    # logit_scale; apply_model_weights rejects a mismatched model_config.
    # weights_only=False matches the trainer's format: load trusted files only.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = CLM(**model_config)
    apply_model_weights(model, checkpoint)
    return model.to(device), checkpoint


def as_chunk_list(chunks):
    # [[shard, index], ...] from YAML or JSON -> comparable list of tuples.
    return [(str(shard), int(index)) for shard, index in chunks]


def check_run_consistency(checkpoint_path, checkpoint, config, datasets):
    # The checkpoint, its training run (run_info.json) and the supplied
    # config must agree on stage, dataset revisions and held-out splits.
    # Otherwise the "test" chunks might have been seen during training.
    # run_info.json sits in the run directory: <output_dir>/checkpoints/<file>.pt
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(checkpoint_path)))
    run_info_path = os.path.join(run_dir, RUN_INFO_NAME)
    if not os.path.exists(run_info_path):
        raise SystemExit(f"No {RUN_INFO_NAME} in {run_dir}; cannot verify the checkpoint's training run")
    with open(run_info_path) as file:
        run_info = json.load(file)

    config_stage = config["training"]["stage"]
    checkpoint_stage = checkpoint.get("training_config", {}).get("stage")
    run_stage = run_info["training_config"]["stage"]
    checks = [
        ("stage (checkpoint vs config)", checkpoint_stage, config_stage),
        ("stage (run_info vs config)", run_stage, config_stage),
        ("train samples (checkpoint vs run_info)",
         checkpoint.get("dataset_num_samples"), run_info["dataset_sizes"]["train_samples"]),
    ]
    for name in ("validation_chunks", "test_chunks"):
        checks.append((f"{name} (run_info vs config)",
                       as_chunk_list(run_info["data_config"][name]), as_chunk_list(config["data"][name])))
    for dataset_name, current in datasets.items():
        saved = run_info["datasets"][dataset_name]
        checks.append((f"{dataset_name} dataset (run_info vs current)",
                       (saved["repo_id"], saved["revision"]), (current["repo_id"], current["revision"])))

    mismatches = [f"{name}: {left!r} != {right!r}" for name, left, right in checks if left != right]
    if mismatches:
        raise SystemExit("Checkpoint, run_info.json and config disagree (possible data leakage):\n  "
                         + "\n  ".join(mismatches))
    return run_info_path


def main():
    args = parse_args()
    if not os.path.isfile(args.checkpoint):
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")
    if os.path.exists(args.output):
        raise SystemExit(f"{args.output} already exists; choose a new --output")
    config = load_config(args.config)
    data_config = config["data"]

    # 1. Both datasets must be complete: questions and answers come from
    #    the Q&A store, the hard-negative candidates from the negative store.
    datasets = {
        "pretraining": verify_dataset(data_config["qa_root"], "pretraining"),
        "midtraining": verify_dataset(data_config["negatives_root"], "midtraining"),
    }

    # 2. Model from the saved checkpoint.
    device = select_device()
    model, checkpoint = load_model(args.checkpoint, config["model"], device)
    run_info_path = check_run_consistency(args.checkpoint, checkpoint, config, datasets)

    # 3. Held-out test split: chunks from the config, questions with at
    #    least one valid hard negative. The stage only affects train splits.
    test_dataset = build_split(
        "test",
        stage=config["training"]["stage"],
        qa_root=data_config["qa_root"],
        negatives_root=data_config["negatives_root"],
        validation_chunks=data_config["validation_chunks"],
        test_chunks=data_config["test_chunks"],
    )

    # 4. Shared evaluation protocol (batch size and candidate seed from config).
    metrics = evaluate_clm(model, test_dataset, **config["evaluation"])

    # 5. Save metrics with everything needed to identify the result.
    training_config = checkpoint.get("training_config", {})
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    save_metrics(
        metrics,
        args.output,
        split="test",
        evaluated_at=now_iso(),
        config_path=os.path.abspath(args.config),
        checkpoint_path=os.path.abspath(args.checkpoint),
        checkpoint_sha256=file_sha256(args.checkpoint),
        run_info_path=run_info_path,
        checkpoint_stage=training_config.get("stage"),
        checkpoint_global_step=checkpoint.get("global_step"),
        checkpoint_validation_accuracy=checkpoint.get("best_validation_accuracy"),
        model_config=model.config,
        test_chunks=data_config["test_chunks"],
        evaluation_config=config["evaluation"],
        datasets=datasets,  # repo ids and pinned revisions
    )

    print(f"Test top-1 accuracy: {metrics['accuracy']:.4f} "
          f"({metrics['num_correct']:,}/{metrics['num_questions']:,})")
    print(f"Expected random accuracy: {metrics['expected_random_accuracy']:.4f}")
    print(f"Evaluation duration: {metrics['evaluation_seconds']:.1f} s | "
          f"scoring latency: {metrics['scoring_ms_per_batch']:.2f} ms/batch, "
          f"{metrics['scoring_ms_per_question']:.4f} ms/question (heads only, no Qwen)")
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
