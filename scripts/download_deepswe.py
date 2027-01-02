"""Download the released DeepSWE embeddings and official split (specs/06-deepswe.md).

Usage:
    python scripts/download_deepswe.py            # about 7 GB into data/deepswe/
    python scripts/download_deepswe.py --dry-run  # sizes only

Every repository is pinned to a revision. After downloading, each file's size is
checked against the Hub metadata and a manifest.json is written per repository.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPTS_DIR)

# Reuse the .env loader of download_data.py (it runs before huggingface_hub is imported).
sys.path.insert(0, SCRIPTS_DIR)
from download_data import format_bytes  # noqa: E402

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

# name -> (repo_id, repo_type, revision); revisions verified when the spec was written.
DEEPSWE_SOURCES = {
    "train": ("tarsur385/deepswe-prm-train-embeddings-8k", "dataset",
              "160ddcf63e4f9a48d5486f5bee2f14d679ba5fad"),
    "eval": ("tarsur385/deepswe-prm-embeddings-8k", "dataset",
             "e57c9483f9cc09eb2328ff41b3aa9c0452dea513"),
    "heads": ("Contrastive-LM/deepswe-clm-heads-8k", "model",
              "c60876f3fdf7a75dc58d33b776e469b7e903d0ee"),
}
DEFAULT_ROOT = os.path.join(PROJECT_ROOT, "data", "deepswe")


def remote_files(api, repo_id, repo_type, revision):
    # {path: size} of every file in the pinned revision, except .gitattributes.
    info = (api.dataset_info if repo_type == "dataset" else api.model_info)(
        repo_id, revision=revision, files_metadata=True)
    return {f.rfilename: f.size for f in info.siblings if f.rfilename != ".gitattributes"}


def download_source(api, name, root, max_workers, dry_run):
    repo_id, repo_type, revision = DEEPSWE_SOURCES[name]
    files = remote_files(api, repo_id, repo_type, revision)
    local_dir = os.path.join(root, name)
    print(f"[{name}] {repo_id}@{revision[:8]}: {len(files)} files, {format_bytes(sum(files.values()))}")
    if dry_run:
        return
    snapshot_download(repo_id, repo_type=repo_type, revision=revision, local_dir=local_dir,
                      allow_patterns=list(files), max_workers=max_workers)

    # Stop on any missing file or size mismatch.
    problems = []
    for path, size in files.items():
        local_path = os.path.join(local_dir, path)
        if not os.path.isfile(local_path):
            problems.append(f"missing {path}")
        elif os.path.getsize(local_path) != size:
            problems.append(f"{path}: {os.path.getsize(local_path)} bytes, expected {size}")
    if problems:
        raise SystemExit(f"[{name}] download check failed:\n  " + "\n  ".join(problems))

    manifest = {"repo_id": repo_id, "repo_type": repo_type, "revision": revision,
                "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "files": files}
    with open(os.path.join(local_dir, "manifest.json"), "w") as file:
        json.dump(manifest, file, indent=2)
    print(f"[{name}] {len(files)}/{len(files)} files verified in {local_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--only", choices=sorted(DEEPSWE_SOURCES), nargs="+", default=None)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    api = HfApi()
    for name in args.only or ("heads", "eval", "train"):
        download_source(api, name, args.root, args.max_workers, args.dry_run)


if __name__ == "__main__":
    main()
