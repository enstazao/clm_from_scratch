"""Download the released CLM embedding datasets (specs/01-data.md).

Usage:
    python scripts/download_data.py --dataset both --dry-run
    python scripts/download_data.py --dataset pretraining --max-workers 8

Authentication (optional; the datasets are public): huggingface_hub uses
HF_TOKEN from the environment, then from a project-root .env file
(HF_TOKEN=hf_...), then the token saved by `hf auth login`. No token is
stored in this script, and .env is ignored by git.
"""

import argparse
import json
import os
import shutil
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_env_file(path):
    # Minimal .env reader (no extra dependency): KEY=VALUE lines, optional
    # "export " prefix and quotes, "#" comments. Variables already set in
    # the environment take precedence. Values are never printed.
    if not os.path.isfile(path):
        return []
    loaded = []
    with open(path) as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.removeprefix("export ").split("=", 1)
            key, value = key.strip(), value.strip().strip("'\"")
            if key.upper() == "HF_TOKEN":
                key = "HF_TOKEN"  # accept hf_token too; huggingface_hub reads HF_TOKEN
            if key and value and key not in os.environ:
                os.environ[key] = value
                loaded.append(key)
    return loaded


# Load .env before importing huggingface_hub so it sees HF_TOKEN.
ENV_KEYS_LOADED = load_env_file(os.path.join(PROJECT_ROOT, ".env"))

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402
from huggingface_hub.utils import disable_progress_bars  # noqa: E402
from tqdm import tqdm  # noqa: E402

# Make `src` importable when the script is run from the project root.
sys.path.insert(0, PROJECT_ROOT)
from src.dataset import CHUNK_FILE_PATTERN, NEGATIVE_SUFFIXES, QA_SUFFIXES  # noqa: E402

DATASETS = {
    "pretraining": {
        "repo_id": "Contrastive-LM/CLM-v0.1-Pretrain-Nemotron",
        "chunk_suffixes": QA_SUFFIXES,
    },
    "midtraining": {
        "repo_id": "jackyk02/nemotron_dqa_qwen3_8b_neg_embeddings",
        "chunk_suffixes": NEGATIVE_SUFFIXES,
    },
}
# Data files plus small documentation files; skips .gitattributes and
# the empty "_chunk_NNNN.done" markers.
DOWNLOAD_SUFFIXES = (".npy", ".parquet", ".json", ".md")
MANIFEST_NAME = "manifest.json"

# Default revisions. Pre-training uses the Q&A revision pinned by the
# independent reproduction (VizuaraAI/system-one-from-scratch,
# pipeline/train_heads.py) so results are comparable. That reproduction
# did not pin the hard-negative store, so it resolves the latest commit.
DEFAULT_REVISIONS = {
    "pretraining": "05ca7d05c043350326c5e86c589b9542962747b4",
    "midtraining": None,
}
SPACE_MARGIN_BYTES = 5 * 1024**3  # keep 5 GiB free after downloading


def format_bytes(num_bytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num_bytes) < 1024 or unit == "TB":
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def manifest_path(local_dir):
    return os.path.join(local_dir, MANIFEST_NAME)


def write_manifest(manifest, local_dir):
    # Atomic write: never leave a half-written manifest.
    os.makedirs(local_dir, exist_ok=True)
    temporary_path = manifest_path(local_dir) + ".tmp"
    with open(temporary_path, "w") as file:
        json.dump(manifest, file, indent=2)
    os.replace(temporary_path, manifest_path(local_dir))


def load_or_create_manifest(dataset_name, local_dir, revision):
    # Reuse the pinned revision and file list if a manifest exists;
    # otherwise resolve the revision to a commit hash and list its files.
    repo_id = DATASETS[dataset_name]["repo_id"]
    if os.path.exists(manifest_path(local_dir)):
        with open(manifest_path(local_dir)) as file:
            manifest = json.load(file)
        if manifest["repo_id"] != repo_id:
            raise SystemExit(f"{manifest_path(local_dir)} belongs to {manifest['repo_id']}, not {repo_id}")
        if revision and manifest["revision"] != revision:
            raise SystemExit(f"{manifest_path(local_dir)} is pinned to {manifest['revision']}, "
                             f"not the requested {revision}; use another --output-dir")
        return manifest, True

    info = HfApi().dataset_info(repo_id, revision=revision, files_metadata=True)  # metadata only
    files = [
        {"path": sibling.rfilename, "size": sibling.size, "complete": False}
        for sibling in info.siblings
        if sibling.rfilename.endswith(DOWNLOAD_SUFFIXES)
    ]
    manifest = {
        "dataset": dataset_name,
        "repo_id": repo_id,
        "revision": info.sha,  # exact commit hash, reused on every resume
        "resolved_at": now_iso(),
        "files": sorted(files, key=lambda entry: entry["path"]),
    }
    return manifest, False


def check_file_sizes(manifest, source):
    # Every expected file needs a known, non-negative integer size;
    # otherwise storage checks and verification would be meaningless.
    invalid = [
        f"{entry.get('path')}: size={entry.get('size')!r}"
        for entry in manifest["files"]
        if isinstance(entry.get("size"), bool)
        or not isinstance(entry.get("size"), int)
        or entry["size"] < 0
    ]
    if invalid:
        raise SystemExit(f"Invalid file sizes in {source}:\n  " + "\n  ".join(invalid))


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def is_complete(local_dir, entry):
    path = os.path.join(local_dir, entry["path"])
    return os.path.isfile(path) and os.path.getsize(path) == entry["size"]


def check_chunk_structure(manifest):
    # Problems in the expected file list itself: chunks missing some of
    # their files, and gaps in chunk numbering (an entirely missing chunk).
    suffixes = DATASETS[manifest["dataset"]]["chunk_suffixes"]
    chunk_files = defaultdict(set)
    for entry in manifest["files"]:
        match = CHUNK_FILE_PATTERN.search(entry["path"])
        if match:
            chunk_files[(match.group(1), int(match.group(2)))].add(entry["path"])

    problems = []
    for (shard, index), paths in sorted(chunk_files.items()):
        for suffix in suffixes:
            if f"{shard}/chunk_{index:04d}{suffix}" not in paths:
                problems.append(f"{shard}/chunk_{index:04d}{suffix} missing from repository listing")

    indices_by_shard = defaultdict(set)
    for shard, index in chunk_files:
        indices_by_shard[shard].add(index)
    for shard, indices in sorted(indices_by_shard.items()):
        gaps = sorted(set(range(max(indices) + 1)) - indices)
        if gaps:
            problems.append(f"{shard}: chunk indices missing from repository listing: {gaps}")
    if not chunk_files:
        problems.append("no chunk files in repository listing")
    return problems, len(chunk_files)


def verify_local_files(manifest, local_dir):
    # Mark each expected file complete or not, and list missing chunks.
    missing_files = []
    for entry in manifest["files"]:
        entry["complete"] = is_complete(local_dir, entry)
        if not entry["complete"]:
            missing_files.append(entry["path"])
    missing_chunks = sorted({
        f"{match.group(1)}/chunk_{match.group(2)}" for path in missing_files
        if (match := CHUNK_FILE_PATTERN.search(path))
    })
    return missing_files, missing_chunks


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------

def download_pending(manifest, local_dir, pending, max_workers):
    # Download files in parallel straight into local_dir, keeping the
    # repository's shard/chunk layout. With local_dir, huggingface_hub
    # resumes partial files and keeps no second copy in its cache.
    lock = threading.Lock()
    failures = []
    progress = tqdm(total=sum(entry["size"] for entry in pending), unit="B",
                    unit_scale=True, desc=manifest["dataset"])

    def download(entry):
        hf_hub_download(
            repo_id=manifest["repo_id"],
            repo_type="dataset",
            filename=entry["path"],
            revision=manifest["revision"],
            local_dir=local_dir,
        )
        return entry

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(download, entry): entry for entry in pending}
        for future in as_completed(futures):
            entry = futures[future]
            try:
                future.result()
            except Exception as error:  # report and continue with other files
                failures.append(f"{entry['path']}: {error}")
                continue
            with lock:
                entry["complete"] = is_complete(local_dir, entry)
                write_manifest(manifest, local_dir)  # record progress
            if not entry["complete"]:
                failures.append(f"{entry['path']}: size mismatch after download")
                continue
            # Count bytes only for files downloaded and verified.
            progress.update(entry["size"])
    progress.close()
    return failures


def existing_ancestor(path):
    # Closest existing path; symlinks are followed by the callers' stat calls.
    existing = os.path.abspath(path)
    while not os.path.exists(existing):
        existing = os.path.dirname(existing)
    return existing


def check_free_space(plans):
    # Datasets may live on different filesystems (e.g. a symlinked
    # data/pretraining on a larger volume), so sum the required bytes per
    # filesystem and compare each sum with that filesystem's free space.
    required_by_device = defaultdict(int)
    path_by_device = {}
    for _, local_dir, _, _, pending_bytes, _ in plans:
        path = existing_ancestor(local_dir)
        device = os.stat(path).st_dev
        required_by_device[device] += pending_bytes
        path_by_device[device] = path

    enough = True
    for device, required_bytes in required_by_device.items():
        available_bytes = shutil.disk_usage(path_by_device[device]).free
        print(f"Required on {path_by_device[device]}: {format_bytes(required_bytes)} "
              f"(+{format_bytes(SPACE_MARGIN_BYTES)} margin); available: {format_bytes(available_bytes)}")
        enough &= required_bytes + SPACE_MARGIN_BYTES <= available_bytes
    return enough


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="data",
                        help="root folder; datasets go to <output-dir>/pretraining and <output-dir>/midtraining")
    parser.add_argument("--dataset", choices=("pretraining", "midtraining", "both"), default="both")
    parser.add_argument("--max-workers", type=int, default=8, help="parallel download workers")
    parser.add_argument("--dry-run", action="store_true",
                        help="resolve revisions and check storage without downloading or writing files")
    parser.add_argument("--pretraining-revision", default=DEFAULT_REVISIONS["pretraining"],
                        help="commit hash or branch of the Q&A store (default: the reproduction's pin)")
    parser.add_argument("--midtraining-revision", default=DEFAULT_REVISIONS["midtraining"],
                        help="commit hash or branch of the hard-negative store (default: latest)")
    args = parser.parse_args()
    if args.max_workers <= 0:
        parser.error("--max-workers must be positive")
    return args


def main():
    args = parse_args()
    names = ["pretraining", "midtraining"] if args.dataset == "both" else [args.dataset]
    # Report only whether a token is used, never its value.
    if "HF_TOKEN" in ENV_KEYS_LOADED:
        print("Using HF_TOKEN from .env")
    elif os.environ.get("HF_TOKEN"):
        print("Using HF_TOKEN from the environment")

    # 1. Plan: pinned revision, expected files, and what is still missing.
    plans = []
    for name in names:
        local_dir = os.path.join(args.output_dir, name)
        revision = args.pretraining_revision if name == "pretraining" else args.midtraining_revision
        manifest, reused = load_or_create_manifest(name, local_dir, revision)
        check_file_sizes(manifest, manifest_path(local_dir) if reused else manifest["repo_id"])
        problems, num_chunks = check_chunk_structure(manifest)
        pending = [entry for entry in manifest["files"] if not is_complete(local_dir, entry)]
        total_bytes = sum(entry["size"] for entry in manifest["files"])
        pending_bytes = sum(entry["size"] for entry in pending)
        print(f"[{name}] {manifest['repo_id']} @ {manifest['revision']} "
              f"({'pinned from manifest' if reused else 'resolved now'})")
        print(f"  {num_chunks} chunks, {len(manifest['files'])} files, {format_bytes(total_bytes)} total; "
              f"{len(pending)} files / {format_bytes(pending_bytes)} still to download")
        for problem in problems:
            print(f"  ERROR: {problem}")
        plans.append((name, local_dir, manifest, pending, pending_bytes, problems))

    # Stop if any repository listing is missing required chunk files.
    if any(plan[5] for plan in plans):
        raise SystemExit("Repository structure check failed; nothing downloaded.")

    # 2. Storage, checked on each filesystem that will hold a dataset.
    if not check_free_space(plans):
        raise SystemExit("Insufficient disk space; free space or choose another --output-dir")

    if args.dry_run:
        print("Dry run: nothing downloaded or written.")
        return

    # 3. Download, then verify every expected file.
    disable_progress_bars()  # one overall progress bar instead of one per file
    all_ok = True
    for name, local_dir, manifest, pending, _, _ in plans:
        write_manifest(manifest, local_dir)  # pin the revision before downloading
        failures = download_pending(manifest, local_dir, pending, args.max_workers)
        missing_files, missing_chunks = verify_local_files(manifest, local_dir)
        manifest["verified_at"] = now_iso()
        manifest["complete"] = not missing_files
        write_manifest(manifest, local_dir)

        num_complete = len(manifest["files"]) - len(missing_files)
        print(f"[{name}] {num_complete}/{len(manifest['files'])} files verified "
              f"(exist with expected size) in {local_dir}")
        for failure in failures:
            print(f"  FAILED: {failure}")
        if missing_files:
            all_ok = False
            print(f"  {len(missing_files)} files missing or wrong size, "
                  f"in chunks: {', '.join(missing_chunks) or 'none'}")
            print("  Re-run the script to resume.")

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
