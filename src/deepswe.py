"""DeepSWE verification: data, fine-tuning and best-of-N evaluation (specs/06-deepswe.md).

Each row of the released data is one agent step: a (state, action) pair of
frozen Qwen3-8B embeddings plus its trajectory, task and outcome. The CLM scores
a step with the cosine of its projected state and action; a trajectory's score
is the mean of its last `window` step scores; best-of-N picks the top trajectory.
"""

import glob
import json
import math
import os
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from src.evaluation import file_sha256
from src.losses import pretraining_loss
from src.trainer import apply_model_weights

EMBEDDING_DIM = 4096
META_COLUMNS = ("trajectory_id", "step_idx", "task_id", "reward")
EMBEDDING_COLUMNS = ("state_embedding", "action_embedding")
SPLIT_FILES = ("task_split.json", "heldout_tasks.json")


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

@dataclass
class DeepSWESteps:
    """Steps in file order. states/actions: float16 [N, D]; the rest are length-N lists."""
    states: torch.Tensor
    actions: torch.Tensor
    trajectory_ids: list
    task_ids: list
    step_idx: list
    rewards: list

    def __len__(self):
        return len(self.task_ids)


def parquet_files(directory):
    # Sorted, so row order is the same on every machine (and as in the official loader).
    files = sorted(glob.glob(os.path.join(directory, "**", "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No parquet files under {directory}")
    return files


def _fixed_list_to_numpy(column, dim):
    # fixed_size_list<halffloat>[dim] -> float16 [rows, dim] without a Python loop.
    values = column.combine_chunks().values.to_numpy(zero_copy_only=False)
    return values.astype(np.float16, copy=False).reshape(-1, dim)


def load_steps(files, keep_tasks, embedding_dim=EMBEDDING_DIM):
    """Read the steps of `keep_tasks`, one parquet file at a time.

    Rows of other tasks are dropped before their embeddings are converted, so
    memory holds only the kept steps.
    """
    keep_tasks = sorted(keep_tasks)
    states, actions = [], []
    meta = {name: [] for name in META_COLUMNS}
    for path in files:
        table = pq.read_table(path, columns=[*META_COLUMNS, *EMBEDDING_COLUMNS])
        table = table.filter(pc.is_in(table.column("task_id"), value_set=pa.array(keep_tasks, type=pa.string())))
        if table.num_rows == 0:
            continue
        states.append(_fixed_list_to_numpy(table.column("state_embedding"), embedding_dim))
        actions.append(_fixed_list_to_numpy(table.column("action_embedding"), embedding_dim))
        for name in META_COLUMNS:
            meta[name].extend(table.column(name).to_pylist())
    if not states:
        raise ValueError("No steps found for the requested tasks")
    return DeepSWESteps(
        states=torch.from_numpy(np.concatenate(states)),
        actions=torch.from_numpy(np.concatenate(actions)),
        trajectory_ids=meta["trajectory_id"], task_ids=meta["task_id"],
        step_idx=meta["step_idx"], rewards=meta["reward"],
    )


def load_task_split(heads_dir):
    """Official task split: train / validation / held-out sets, plus file hashes."""
    with open(os.path.join(heads_dir, "task_split.json")) as file:
        split = json.load(file)
    with open(os.path.join(heads_dir, "heldout_tasks.json")) as file:
        heldout = json.load(file)
    tasks = {"train": set(split["train_tasks"]), "validation": set(split["val_tasks"]),
             "heldout": set(split["holdout"])}
    if tasks["heldout"] != set(heldout):
        raise ValueError("task_split.json holdout differs from heldout_tasks.json")
    # Leakage guard: the three sets must be disjoint.
    for a, b in (("train", "validation"), ("train", "heldout"), ("validation", "heldout")):
        if tasks[a] & tasks[b]:
            raise ValueError(f"{a} and {b} tasks overlap: {sorted(tasks[a] & tasks[b])[:5]}")
    hashes = {name: file_sha256(os.path.join(heads_dir, name)) for name in SPLIT_FILES}
    return tasks, hashes


def group_codes(steps):
    """Integer code per step; equal codes = same (task, step_idx), never contrasted."""
    codes = {}
    return torch.tensor([codes.setdefault((task, step), len(codes))
                         for task, step in zip(steps.task_ids, steps.step_idx)])


# ----------------------------------------------------------------------------
# Scoring and evaluation
# ----------------------------------------------------------------------------

@torch.no_grad()
def step_scores(model, states, actions, device, chunk_size=8192):
    """Cosine of projected state and action per step: [N] (no similarity scale)."""
    scores = []
    for start in range(0, len(states), chunk_size):
        s = model.encode_states(states[start:start + chunk_size].to(device).float())   # [C, 512]
        a = model.encode_actions(actions[start:start + chunk_size].to(device).float())  # [C, 512]
        scores.append((s * a).sum(dim=-1).cpu())
    return torch.cat(scores)


def final_window_mean(scores, window):
    if not scores:
        raise ValueError("cannot aggregate an empty trajectory")
    tail = scores[-window:]
    return sum(tail) / len(tail)


def best_of_n(candidates, n):
    """Expected outcome of best-of-n over (score, passed) candidates.

    Exact expectation over a uniformly chosen n-subset, with uniform
    tie-breaking among equal top scores (same as the official bon_eval.py).
    Returns selected, random and oracle success probabilities.
    """
    if not 1 <= n <= len(candidates):
        raise ValueError(f"invalid candidate budget n={n} for {len(candidates)} candidates")
    blocks = defaultdict(list)
    for score, passed in candidates:
        if not math.isfinite(score) or passed not in (0, 1):
            raise ValueError("finite scores and binary outcomes are required")
        blocks[score].append(passed)

    def choose(count):
        return math.comb(count, n) if count >= n else 0

    denominator = choose(len(candidates))
    selected, lower = 0.0, 0
    # A subset's top score is s with probability C(below+equal, n) - C(below, n).
    for _, outcomes in sorted(blocks.items()):
        probability = (choose(lower + len(outcomes)) - choose(lower)) / denominator
        selected += probability * sum(outcomes) / len(outcomes)
        lower += len(outcomes)
    passed = sum(p for _, p in candidates)
    return {"selected": selected, "random": passed / len(candidates),
            "oracle": 1 - choose(len(candidates) - passed) / denominator}


def trajectories(steps, scores):
    """Group step scores by trajectory, ordered by step_idx: {id: (task, passed, [scores])}."""
    grouped = defaultdict(list)
    info = {}
    for index, trajectory in enumerate(steps.trajectory_ids):
        grouped[trajectory].append((steps.step_idx[index], float(scores[index])))
        info[trajectory] = (steps.task_ids[index], float(steps.rewards[index]) > 0.5)
    result = {}
    for trajectory, pairs in grouped.items():
        step_numbers = [step for step, _ in pairs]
        if len(set(step_numbers)) != len(step_numbers):
            raise ValueError(f"duplicate step_idx in trajectory {trajectory}")
        task, passed = info[trajectory]
        result[trajectory] = (task, passed, [score for _, score in sorted(pairs)])
    return result


def evaluate_best_of_n(model, steps, device, n=4, window=12):
    """Best-of-n success rate over the tasks in `steps`, plus random and oracle."""
    start = time.perf_counter()
    scores = step_scores(model, steps.states, steps.actions, device)
    by_task = defaultdict(list)
    for trajectory, (task, passed, trajectory_scores) in sorted(trajectories(steps, scores).items()):
        by_task[task].append((trajectory, final_window_mean(trajectory_scores, window), int(passed)))

    selected = random_pick = oracle = 0.0
    picks, mixed = {}, 0
    for task, candidates in sorted(by_task.items()):
        outcome = best_of_n([(score, passed) for _, score, passed in candidates], min(n, len(candidates)))
        selected += outcome["selected"]
        random_pick += outcome["random"]
        oracle += outcome["oracle"]
        mixed += 0 < sum(p for _, _, p in candidates) < len(candidates)
        best = max(score for _, score, _ in candidates)
        picks[task] = [trajectory for trajectory, score, _ in candidates if score == best]
    num_tasks = len(by_task)
    return {
        "success_rate": selected / num_tasks, "successes": round(selected), "num_tasks": num_tasks,
        "random_pick": random_pick / num_tasks, "oracle": oracle / num_tasks,
        "num_rollouts": sum(len(c) for c in by_task.values()),
        "passing_rollouts": sum(p for c in by_task.values() for _, _, p in c),
        "mixed_tasks": mixed, "n": n, "window": window, "picks": picks,
        "scoring_seconds": time.perf_counter() - start,
    }


@torch.no_grad()
def within_task_top1(model, steps, device, max_steps_per_task=4096):
    """Fraction of steps whose true action ranks first among the same task's steps.

    Same-group (task, step_idx) alternatives are masked, as in training.
    """
    codes = group_codes(steps)
    task_rows = defaultdict(list)
    for index, task in enumerate(steps.task_ids):
        task_rows[task].append(index)
    hits = total = 0
    for task in sorted(task_rows):
        rows = torch.tensor(task_rows[task][:max_steps_per_task])
        if len(rows) < 2:
            continue
        s = model.encode_states(steps.states[rows].to(device).float())    # [M, 512]
        a = model.encode_actions(steps.actions[rows].to(device).float())  # [M, 512]
        similarity = s @ a.T                                              # [M, M]
        member_codes = codes[rows].to(device)
        same = member_codes.unsqueeze(0) == member_codes.unsqueeze(1)
        same.fill_diagonal_(False)
        similarity = similarity.masked_fill(same, float("-inf"))
        rank = (similarity > similarity.diagonal().unsqueeze(1)).sum(dim=1)
        hits += (rank == 0).sum().item()
        total += len(rows)
    return hits / max(1, total)


# ----------------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------------

def load_weights(model, source):
    """Load heads + logit_scale from our .pt, a .safetensors export, or an official head.

    Official checkpoints use the same key names (inp, hidden.0, norms.0, out).
    Returns the SHA-256 of the loaded file.
    """
    if source.endswith(".safetensors"):
        from safetensors.torch import load_file
        model.load_state_dict(load_file(source), strict=True)
    else:
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        apply_model_weights(model, checkpoint)
    return file_sha256(source)


def resolve_weights(source):
    """'hf://<repo>/<folder>' -> local path of <folder>/model.safetensors; else unchanged."""
    if not source.startswith("hf://"):
        return source
    from huggingface_hub import hf_hub_download
    repo_and_folder = source[len("hf://"):]
    repo_id, folder = repo_and_folder.rsplit("/", 1)
    return hf_hub_download(repo_id, f"{folder}/model.safetensors")


# ----------------------------------------------------------------------------
# Fine-tuning
# ----------------------------------------------------------------------------

@dataclass
class FinetuneConfig:
    init_weights: str = "hf://enstazao/clm_from_scratch/midtraining"
    output_dir: str = "runs/deepswe"
    batch_size: int = 512
    learning_rate: Optional[float] = None  # None -> official rule (about 1.155e-3)
    weight_decay: float = 0.0
    grad_clip_norm: float = 1.0
    epochs: int = 20
    patience: int = 5
    min_improvement: float = 1e-4
    warmup_fraction: float = 0.1
    seed: int = 1234
    max_validation_steps_per_task: int = 4096

    def __post_init__(self):
        for name in ("batch_size", "epochs", "patience", "max_validation_steps_per_task"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.batch_size < 2:
            raise ValueError("in-batch InfoNCE needs batch_size >= 2")

    def peak_learning_rate(self, hidden_dim):
        # Official default: 2e-3 * sqrt(1024 / width) * sqrt(batch / 1024).
        if self.learning_rate is not None:
            return self.learning_rate
        return 2e-3 * math.sqrt(1024 / hidden_dim) * math.sqrt(self.batch_size / 1024)


def epoch_batches(num_samples, batch_size, generator):
    """Random permutation split into batches; batches smaller than 2 are dropped."""
    order = torch.randperm(num_samples, generator=generator)
    return [order[i:i + batch_size] for i in range(0, num_samples, batch_size)
            if len(order[i:i + batch_size]) >= 2]


def finetune(model, train_steps, validation_steps, config, device, run_info=None, log=print):
    """Epoch-based fine-tuning with OneCycle LR and early stopping on within-task top-1.

    Writes metrics.jsonl, checkpoints/best.pt (best epoch, epoch 0 included) and
    checkpoints/final.pt. Returns a summary dict.
    """
    os.makedirs(os.path.join(config.output_dir, "checkpoints"), exist_ok=True)
    metrics_path = os.path.join(config.output_dir, "metrics.jsonl")
    if os.path.exists(metrics_path):
        raise FileExistsError(f"{metrics_path} exists; choose a new output_dir")

    model.to(device)
    train_codes = group_codes(train_steps).to(device)
    train_states = train_steps.states.to(device)    # float16 [N, 4096]
    train_actions = train_steps.actions.to(device)  # float16 [N, 4096]

    learning_rate = config.peak_learning_rate(model.config["hidden_dim"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=config.weight_decay)
    generator = torch.Generator().manual_seed(config.seed)
    steps_per_epoch = len(epoch_batches(len(train_steps), config.batch_size, torch.Generator().manual_seed(0)))
    total_steps = steps_per_epoch * config.epochs
    # pct_start 0.11 when total_steps == 10 avoids a division by zero in OneCycleLR (official fix).
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate, total_steps=total_steps,
        pct_start=config.warmup_fraction if total_steps != 10 else 0.11, anneal_strategy="cos")

    def write(record):
        with open(metrics_path, "a") as file:
            file.write(json.dumps(record) + "\n")

    def save(name, epoch, metrics):
        torch.save({"state_head": model.state_head.state_dict(),
                    "action_head": model.action_head.state_dict(),
                    "logit_scale": model.logit_scale.detach().cpu(),
                    "model_config": model.config, "finetune_config": asdict(config),
                    "learning_rate": learning_rate, "epoch": epoch, "metrics": metrics,
                    "run_info": run_info or {}},
                   os.path.join(config.output_dir, "checkpoints", name))

    def validate(epoch, train_loss=None, started=None):
        model.eval()
        metrics = {"event": "validation", "epoch": epoch,
                   "within_task_top1": within_task_top1(model, validation_steps, device,
                                                        config.max_validation_steps_per_task),
                   "similarity_scale": model.similarity_scale().item()}
        if train_loss is not None:
            metrics.update(train_loss=train_loss, minutes=(time.time() - started) / 60)
        model.train()
        write(metrics)
        log(json.dumps(metrics))
        return metrics

    log(f"train {len(train_steps)} steps | {steps_per_epoch} batches/epoch | peak lr {learning_rate:.3e}")
    best_metrics = validate(0)
    best, best_epoch, stale = best_metrics["within_task_top1"], 0, 0
    save("best.pt", 0, best_metrics)

    model.train()
    started = time.time()
    scheduler_steps = 0
    epoch = 0
    for epoch in range(1, config.epochs + 1):
        losses = []
        for batch in epoch_batches(len(train_steps), config.batch_size, generator):
            batch = batch.to(device)
            similarity = model(train_states[batch].float(), train_actions[batch].float())  # [b, b]
            loss = pretraining_loss(similarity, train_codes[batch])  # same-group pairs masked
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()
            if scheduler_steps < total_steps:
                scheduler.step()
                scheduler_steps += 1
            losses.append(loss.item())
        metrics = validate(epoch, sum(losses) / len(losses), started)
        save("final.pt", epoch, metrics)
        if metrics["within_task_top1"] > best + config.min_improvement:
            best, best_epoch, stale = metrics["within_task_top1"], epoch, 0
            save("best.pt", epoch, metrics)
        else:
            stale += 1
            if stale >= config.patience:
                log(f"early stop at epoch {epoch} (best epoch {best_epoch})")
                break
    summary = {"event": "training_end", "best_epoch": best_epoch, "best_within_task_top1": best,
               "epochs_run": epoch, "minutes": (time.time() - started) / 60}
    write(summary)
    return summary


# ----------------------------------------------------------------------------
# Data loading from a config, with the acceptance checks of the spec
# ----------------------------------------------------------------------------

def load_deepswe(data_config, parts=("train", "validation", "heldout")):
    """Load the requested parts and check them against data_config["expected"].

    train / validation come from the training pool; heldout comes from the
    evaluation rollouts. The held-out tasks' pool trajectories are never loaded.
    """
    tasks, split_hashes = load_task_split(data_config["heads_dir"])
    expected = data_config.get("expected", {})
    for name, key in (("train", "train_tasks"), ("validation", "validation_tasks"), ("heldout", "heldout_tasks")):
        _check(key, len(tasks[name]), expected)

    loaded = {}
    if "train" in parts or "validation" in parts:
        pool = parquet_files(data_config["train_dir"])
        for name in ("train", "validation"):
            if name in parts:
                loaded[name] = load_steps(pool, tasks[name])
                _check(f"{name}_steps", len(loaded[name]), expected)
                missing = tasks[name] - set(loaded[name].task_ids)
                if missing:
                    raise ValueError(f"{name}: {len(missing)} tasks have no steps, e.g. {sorted(missing)[:3]}")
    if "heldout" in parts:
        heldout = load_steps(parquet_files(data_config["eval_dir"]), tasks["heldout"])
        outcome = {}
        for trajectory, reward in zip(heldout.trajectory_ids, heldout.rewards):
            outcome[trajectory] = float(reward) > 0.5
        _check("heldout_rollouts", len(outcome), expected)
        _check("heldout_passing_rollouts", sum(outcome.values()), expected)
        if set(heldout.task_ids) != tasks["heldout"]:
            raise ValueError("evaluation rollouts do not cover every held-out task")
        loaded["heldout"] = heldout
    return loaded, tasks, split_hashes


def _check(key, value, expected):
    if key in expected and value != expected[key]:
        raise ValueError(f"data check failed: {key} = {value}, expected {expected[key]}")
