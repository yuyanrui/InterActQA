"""Deterministic epoch planning and durable local/NFS training state.

The planner never repeats a real example to fill a distributed batch. Empty
tail ranks receive a dummy forward with zero loss, preserving FSDP collectives.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_torch_save(path, value):
    import torch

    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def epoch_order(length, seed, epoch):
    indices = list(range(length))
    random.Random(seed + epoch).shuffle(indices)
    return indices


def plan_window(order, offset, world_size, rank, accumulation_steps):
    """Return local (row_index, valid) slots and the global normalization count."""
    if not (0 <= rank < world_size) or accumulation_steps < 1:
        raise ValueError("Invalid rank/world size/accumulation")
    if not 0 <= offset < len(order):
        raise ValueError("Window offset must point to an unconsumed example")
    end = min(len(order), offset + world_size * accumulation_steps)
    slots = []
    for start in range(offset, end, world_size):
        position = start + rank
        slots.append((order[position], True) if position < end else (order[0], False))
    return {
        "slots": slots,
        "valid_global": end - offset,
        "next_offset": end,
        "microsteps": len(slots),
    }


def planned_sft_steps(length, world_size, accumulation_steps, epochs):
    return math.ceil(length / (world_size * accumulation_steps)) * epochs


def balanced_window(order, offset, world_size, rank, accumulation_steps, costs):
    """Preserve each optimizer window's exact members; balance its microsteps.

    Sorting descending places the largest world_size examples in the first
    microstep, then the next largest in the second. For two synchronized
    microsteps this minimizes the sum of their maximum estimated lengths.
    No example moves into a different optimizer update.
    """
    end = min(len(order), offset + world_size * accumulation_steps)
    indices = sorted(order[offset:end], key=lambda index: (-costs[index], index))
    result = plan_window(indices, 0, world_size, rank, accumulation_steps)
    result["next_offset"] = end
    return result


def learning_rate_factor(update, total_steps, scheduler, warmup_steps=0):
    if warmup_steps and update < warmup_steps:
        return update / warmup_steps
    fraction = min(
        1.0, max(0.0, (update - warmup_steps) / max(1, total_steps - warmup_steps))
    )
    if scheduler == "cosine":
        return 0.5 * (1 + math.cos(math.pi * fraction))
    return 1.0 - fraction if scheduler == "linear" else 1.0


def capture_rng():
    import numpy as np
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    import numpy as np
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"])


def complete_checkpoint(path):
    path = Path(path)
    return path.is_dir() and (path / "COMPLETE.json").is_file()


def resolve_resume(output, requested):
    if not requested:
        return None
    if requested == "latest":
        marker = Path(output) / "latest_checkpoint.json"
        if not marker.is_file():
            raise ValueError(f"No durable checkpoint marker exists: {marker}")
        candidate = Path(json.loads(marker.read_text())["path"])
    else:
        candidate = Path(requested)
    if not complete_checkpoint(candidate):
        raise ValueError(
            f"Checkpoint is incomplete or missing its COMPLETE marker: {candidate}"
        )
    return str(candidate.resolve())


def retain_checkpoints(output, keep, protected=()):
    """Remove only completed, numbered checkpoints owned by this training run."""
    if keep < 1:
        raise ValueError("Keep at least one durable checkpoint")
    protected = {str(Path(path).resolve()) for path in protected if path}
    candidates = []
    for path in Path(output).glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if suffix.isdigit() and complete_checkpoint(path):
            candidates.append((int(suffix), path))
    candidates.sort(reverse=True)
    removed = []
    for _, path in candidates[keep:]:
        if str(path.resolve()) not in protected:
            shutil.rmtree(path)
            removed.append(str(path))
    return removed


def validate_resume(saved, current):
    """Do not silently change optimization, labels, or frozen-reference identity."""
    keys = (
        "stage",
        "tuning",
        "fsdp",
        "world_size",
        "data_sha256",
        "dataset_examples",
        "seed",
        "epochs",
        "gradient_accumulation_steps",
        "learning_rate",
        "weight_decay",
        "scheduler",
        "warmup_steps",
        "effective_steps",
        "dtype",
        "min_image_tokens",
        "max_image_tokens",
        "max_completion_tokens",
        "max_prompt_tokens",
        "group_size",
        "beta",
        "clip_epsilon",
        "policy_iterations",
        "sft_checkpoint",
        "rollout_mode",
        "rollout_batch_size",
        "attention",
        "max_grad_norm",
        "iou_threshold",
        "spacy_model",
        "activation_offload",
    )
    different = {
        key: [saved.get(key), current.get(key)]
        for key in keys
        if saved.get(key) != current.get(key)
    }
    if different:
        raise ValueError(
            f"Resume configuration differs from saved training: {different}"
        )


def truncate_step_logs(output, step):
    """Discard uncheckpointed tail records before deterministically replaying them."""
    for name in ("metrics.jsonl", "rollouts.jsonl"):
        path = Path(output) / name
        if not path.exists():
            continue
        temporary = path.with_name(path.name + f".resume.{os.getpid()}")
        with path.open() as source, temporary.open("w") as destination:
            for line in source:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue  # A process may have died during its last write.
                if record.get("step", 0) <= step:
                    destination.write(line)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, path)
