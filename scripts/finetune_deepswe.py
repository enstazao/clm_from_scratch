"""Fine-tune the mid-trained CLM on DeepSWE steps (specs/06-deepswe.md).

Usage:
    python scripts/finetune_deepswe.py --config configs/deepswe.yaml
    python scripts/finetune_deepswe.py --config configs/deepswe.yaml --seed 42 --output-dir runs/deepswe_seed42
    python scripts/finetune_deepswe.py --config configs/deepswe.yaml --init-weights CLM_v0.1-8B.pt \
        --output-dir runs/deepswe_official_init

Trains on the 59 official training tasks, selects the epoch by within-task
top-1 on the 7 validation tasks, and never loads the 38 held-out tasks.
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train import load_config, now_iso  # noqa: E402
from src.deepswe import FinetuneConfig, finetune, load_deepswe, load_weights, resolve_weights  # noqa: E402
from src.model import CLM  # noqa: E402
from src.trainer import select_device, set_seed  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None, help="override training.seed")
    parser.add_argument("--output-dir", default=None, help="override training.output_dir")
    parser.add_argument("--init-weights", default=None,
                        help="override training.init_weights (.pt, .safetensors or hf://repo/folder)")
    parser.add_argument("--device", default=None, help="cpu, mps or cuda (default: best available)")
    args = parser.parse_args()

    config = load_config(args.config)
    training = dict(config["training"])
    if args.seed is not None:
        training["seed"] = args.seed
    if args.output_dir is not None:
        training["output_dir"] = args.output_dir
    if args.init_weights is not None:
        training["init_weights"] = args.init_weights
    finetune_config = FinetuneConfig(**training)
    device = torch.device(args.device) if args.device else select_device()

    set_seed(finetune_config.seed)
    data, tasks, split_hashes = load_deepswe(config["data"], parts=("train", "validation"))
    print(f"loaded train {len(data['train'])} steps / {len(tasks['train'])} tasks, "
          f"validation {len(data['validation'])} steps / {len(tasks['validation'])} tasks")

    model = CLM(**config["model"])
    init_path = resolve_weights(finetune_config.init_weights)
    init_sha256 = load_weights(model, init_path)

    manifests = {}
    for name in ("train", "eval", "heads"):
        with open(os.path.join(os.path.dirname(config["data"]["train_dir"]), name, "manifest.json")) as file:
            manifest = json.load(file)
        manifests[name] = {"repo_id": manifest["repo_id"], "revision": manifest["revision"]}

    run_info = {
        "created_at": now_iso(), "config_path": os.path.abspath(args.config),
        "model_config": model.config, "finetune_config": vars(finetune_config),
        "init_weights": finetune_config.init_weights, "init_weights_sha256": init_sha256,
        "datasets": manifests, "split_file_sha256": split_hashes,
        "num_steps": {"train": len(data["train"]), "validation": len(data["validation"])},
        "num_tasks": {name: len(value) for name, value in tasks.items()},
        "device": str(device), "torch_version": torch.__version__,
    }
    os.makedirs(finetune_config.output_dir, exist_ok=True)
    with open(os.path.join(finetune_config.output_dir, "run_info.json"), "w") as file:
        json.dump(run_info, file, indent=2)

    summary = finetune(model, data["train"], data["validation"], finetune_config, device, run_info)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
