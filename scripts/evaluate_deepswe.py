"""Best-of-4 evaluation on the 38 held-out DeepSWE tasks (specs/06-deepswe.md).

Usage:
    python scripts/evaluate_deepswe.py --config configs/deepswe.yaml
    python scripts/evaluate_deepswe.py --config configs/deepswe.yaml \
        --selector finetuned=runs/deepswe/checkpoints/best.pt --selector seed42=runs/deepswe_seed42/checkpoints/best.pt

Default selectors:
    midtrained_zero_shot  our mid-trained heads, no fine-tuning (training.init_weights)
    finetuned             runs/deepswe/checkpoints/best.pt, if it exists
    official_head         the released DeepSWE head; must give 31/38 (checks this evaluator)
Random pick and oracle are reported once, as they do not depend on the selector.
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.train import load_config, now_iso  # noqa: E402
from src.deepswe import evaluate_best_of_n, load_deepswe, load_weights, resolve_weights  # noqa: E402
from src.model import CLM  # noqa: E402
from src.trainer import select_device  # noqa: E402

OFFICIAL_HEAD_SHA256 = "554989fe88635606cb978dc45a1ce083be1990c4a51e551ea3b6055ead1a029a"


def default_selectors(config):
    selectors = {"midtrained_zero_shot": config["training"]["init_weights"]}
    finetuned = os.path.join(config["training"]["output_dir"], "checkpoints", "best.pt")
    if os.path.exists(finetuned):
        selectors["finetuned"] = finetuned
    selectors["official_head"] = os.path.join(config["data"]["heads_dir"], "best_head.pt")
    return selectors


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--selector", action="append", default=None, metavar="NAME=WEIGHTS",
                        help="weights to evaluate (.pt, .safetensors or hf://repo/folder); repeatable")
    parser.add_argument("--output", default=None, help="default: evaluation.output from the config")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    evaluation = config["evaluation"]
    device = torch.device(args.device) if args.device else select_device()
    selectors = (dict(item.split("=", 1) for item in args.selector) if args.selector
                 else default_selectors(config))

    data, tasks, split_hashes = load_deepswe(config["data"], parts=("heldout",))
    heldout = data["heldout"]
    print(f"held-out: {len(tasks['heldout'])} tasks, {len(heldout)} steps")

    results = {}
    for name, source in selectors.items():
        model = CLM(**config["model"])
        path = resolve_weights(source)
        sha256 = load_weights(model, path)
        if name == "official_head" and sha256 != OFFICIAL_HEAD_SHA256:
            raise ValueError(f"official head SHA-256 mismatch: {sha256}")
        model.to(device).eval()
        metrics = evaluate_best_of_n(model, heldout, device, n=evaluation["n"], window=evaluation["window"])
        metrics.update(weights=source, weights_sha256=sha256)
        results[name] = metrics
        print(f"{name:22s} {metrics['success_rate']:6.1%}  ({metrics['successes']}/{metrics['num_tasks']})")

    first = next(iter(results.values()))
    print(f"{'random pick':22s} {first['random_pick']:6.1%}\n{'oracle':22s} {first['oracle']:6.1%}"
          f"   ({first['mixed_tasks']} mixed tasks, {first['num_rollouts']} rollouts)")

    manifests = {}
    for name in ("eval", "heads"):
        with open(os.path.join(config["data"][f"{name}_dir"], "manifest.json")) as file:
            manifest = json.load(file)
        manifests[name] = {"repo_id": manifest["repo_id"], "revision": manifest["revision"]}
    output = args.output or evaluation["output"]
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w") as file:
        json.dump({"evaluated_at": now_iso(), "config_path": os.path.abspath(args.config),
                   "split": "heldout", "n": evaluation["n"], "window": evaluation["window"],
                   "random_pick": first["random_pick"], "oracle": first["oracle"],
                   "mixed_tasks": first["mixed_tasks"], "datasets": manifests,
                   "split_file_sha256": split_hashes, "device": str(device),
                   "selectors": results}, file, indent=2)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
