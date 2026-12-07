# Copyright 2025 The HuggingFace Team. All rights reserved.
# Copyright 2026 InterActQA contributors.
# Licensed under the Apache License, Version 2.0; see licenses/Apache-2.0.txt.
#
# Modified implementation, adapted from QiWang98/VideoRFT's
# src/r1-v/src/open_r1/trainer/grpo_trainer.py at
# bba609969e66c66e152b15399488f0ad94051e3a. Changes: image QA input,
# masked SFT, evidence rewards, fixed old policy probabilities and clipping,
# frozen SFT reference adapter, sequential rollouts, Accelerate without TRL.
"""SFT and clipped GRPO for Qwen2.5-VL on CUDA/HIP.

Single-device, Accelerate DDP, and native FSDP1 FULL_SHARD are supported.
FSDP keeps FP32 optimizer parameter shards and uses BF16/FP16 compute.
Full-parameter fine-tuning is used by default; LoRA is also supported as a lightweight option.
No reference answers or evidence are ever included in the RL model prompt.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
from pathlib import Path
import time
from datetime import timedelta
from . import runtime


UPSTREAM_COMMIT = "bba609969e66c66e152b15399488f0ad94051e3a"


def completion_mask(token_ids, eos_token_ids):
    """Include the first EOS, exclude all following tokens; support multiple EOS."""
    import torch

    if isinstance(eos_token_ids, int):
        eos_token_ids = [eos_token_ids]
    is_eos = torch.zeros_like(token_ids, dtype=torch.bool)
    for token_id in eos_token_ids or []:
        is_eos |= token_ids.eq(token_id)
    # The EOS at the current position still contributes to the objective.
    before = is_eos.long().cumsum(-1) - is_eos.long()
    return before.eq(0).to(torch.float32)


def group_advantages(rewards, epsilon=1e-4):
    """VideoRFT uses sample standard deviation within each independent group."""
    if rewards.numel() < 2:
        raise ValueError("GRPO needs at least two completions per prompt")
    return (rewards - rewards.mean()) / (rewards.std(correction=1) + epsilon)


def grpo_objective(
    logps, old_logps, reference_logps, advantage, mask, beta=0.04, clip_epsilon=0.2
):
    """Per-completion clipped importance objective plus nonnegative KL estimator.

    old_logps and reference_logps are fixed tensors from before any updates
    on this rollout group. No detach-self approximation is used for the ratio.
    Numerical guards only affect extreme importance/KL ratios.
    """
    import torch

    ratio = (logps - old_logps.detach()).clamp(-20, 20).exp()
    surrogate = torch.minimum(
        ratio * advantage,
        ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantage,
    )
    delta = (reference_logps.detach() - logps).clamp(-20, 20)
    kl = delta.exp() - delta - 1
    denominator = mask.sum().clamp_min(1)
    loss = ((-surrogate + beta * kl) * mask).sum() / denominator
    metrics = {
        "kl": (kl.detach() * mask).sum() / denominator,
        "clip_fraction": (((ratio.detach() - 1).abs() > clip_epsilon) * mask).sum()
        / denominator,
    }
    return loss, metrics


def selected_logps(logits, targets, chunk_size=32):
    """Compute FP32 token log probabilities without a full FP32 logits copy."""
    import torch

    parts = []
    for start in range(0, targets.shape[-1], chunk_size):
        chunk = logits[:, start : start + chunk_size].float()
        target = targets[:, start : start + chunk_size]
        parts.append(
            chunk.gather(-1, target.unsqueeze(-1)).squeeze(-1)
            - torch.logsumexp(chunk, dim=-1)
        )
    return torch.cat(parts, dim=-1)


def response_logps(model, inputs, n_completion):
    """Request only response logits from modern Qwen2.5-VL's LM head."""
    if n_completion < 1:
        raise ValueError("Empty completion cannot be optimized")
    outputs = model(**inputs, use_cache=False, logits_to_keep=n_completion + 1)
    logits = outputs.logits[:, -(n_completion + 1) : -1]
    return selected_logps(logits, inputs["input_ids"][:, -n_completion:])


def processor_inputs(row, processor, device, args):
    """One original image per prompt; let the processor perform its own resize."""
    from PIL import Image
    from .data import make_messages

    messages = make_messages(row, image_max_pixels=args.max_image_tokens * 28 * 28)
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_path = row.get("image_path") or row.get("image")
    if not isinstance(image_path, str):
        raise ValueError("Prepared data must supply an absolute image_path or image")
    with Image.open(image_path) as raw:
        image = raw.convert("RGB")
        inputs = processor(
            text=[text],
            images=[image],
            return_tensors="pt",
            padding=False,
            add_special_tokens=False,
        )
    # Do not truncate: truncation may remove half of the vision token block.
    if inputs["input_ids"].shape[-1] > args.max_prompt_tokens:
        raise ValueError(f"Prompt exceeds --max-prompt-tokens: {row.get('qa_id')}")
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }


def with_completion(prompt_inputs, tokens, mask=None):
    """Do not repeat flattened vision patches: each forward contains one image."""
    import torch

    inputs = dict(prompt_inputs)
    inputs["input_ids"] = torch.cat((prompt_inputs["input_ids"], tokens), dim=-1)
    tail_mask = torch.ones_like(tokens) if mask is None else mask.to(torch.long)
    inputs["attention_mask"] = torch.cat(
        (prompt_inputs["attention_mask"], tail_mask), dim=-1
    )
    # Processor-only token type IDs describe the prompt, not the appended response.
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in inputs:
            inputs[key] = torch.cat((inputs[key], torch.zeros_like(tokens)), dim=-1)
    return inputs


def _activate_policy(model, adapter):
    """PEFT set_adapter changes requires_grad; always re-freeze reference weights."""
    model.set_adapter(adapter)
    for name, parameter in model.named_parameters():
        if ".reference." in name:
            parameter.requires_grad_(False)


@contextlib.contextmanager
def reference_policy(model, using_adapter):
    if using_adapter:
        _activate_policy(model, "reference")
    try:
        yield model
    finally:
        if using_adapter:
            _activate_policy(model, "default")


def load_models(args, accelerator):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
        args.dtype
    ]
    processor_source = args.resume_checkpoint or (
        args.sft_checkpoint if args.stage == "rl" else args.model
    )
    processor = AutoProcessor.from_pretrained(
        processor_source,
        min_pixels=args.min_image_tokens * 28 * 28,
        max_pixels=args.max_image_tokens * 28 * 28,
        local_files_only=args.local_files_only,
    )
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    # Native AdamW has no separate FP32 master parameter copy. Full fine-tuning
    # therefore keeps trainable weights/states FP32 and uses autocast for compute;
    # loading full trainable weights in BF16 would round away small 1e-6 updates.
    # PEFT independently promotes trainable LoRA adapters to FP32.
    weight_dtype = torch.float32 if args.tuning == "full" else dtype
    common = {
        "dtype": weight_dtype,
        "attn_implementation": args.attention,
        "local_files_only": args.local_files_only,
    }
    checkpoint = Path(args.sft_checkpoint) if args.sft_checkpoint else None
    adapter_checkpoint = (
        checkpoint is not None and (checkpoint / "adapter_config.json").exists()
    )
    if args.stage == "rl" and args.tuning == "lora" and not adapter_checkpoint:
        raise ValueError(
            "LoRA RL requires an SFT adapter checkpoint from --tuning lora"
        )
    if args.stage == "rl" and args.tuning == "full" and adapter_checkpoint:
        raise ValueError(
            "Full RL requires a full SFT checkpoint; merge the SFT adapter explicitly first"
        )
    source = (
        args.resume_checkpoint
        if args.tuning == "full" and args.resume_checkpoint
        else (
            args.sft_checkpoint
            if args.stage == "rl" and args.tuning == "full"
            else args.model
        )
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(source, **common)
    reference = None
    if args.tuning == "lora":
        from peft import LoraConfig, PeftModel, get_peft_model

        if args.stage == "sft" and not args.resume_checkpoint:
            model = get_peft_model(
                model,
                LoraConfig(
                    r=args.lora_rank,
                    lora_alpha=args.lora_alpha,
                    lora_dropout=0.0,
                    target_modules=[
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                    task_type="CAUSAL_LM",
                    bias="none",
                ),
            )
        else:
            model = PeftModel.from_pretrained(
                model, args.resume_checkpoint or args.sft_checkpoint, is_trainable=True
            )
            # BOTH adapters start from SFT. Disabling the adapter would incorrectly
            # penalize KL against the pre-SFT base model.
            if args.stage == "rl":
                model.load_adapter(
                    args.sft_checkpoint, adapter_name="reference", is_trainable=False
                )
                _activate_policy(model, "default")
    elif args.stage == "rl":
        reference = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.sft_checkpoint, **common
        )
        reference.requires_grad_(False).eval()
        if not args.fsdp:
            reference.to(accelerator.device)
    if args.gradient_checkpointing and not args.fsdp:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if args.tuning == "lora":
            model.enable_input_require_grads()
    # Keep stochastic dropout from corrupting fixed-policy importance ratios.
    if args.stage == "rl":
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
    model.config.use_cache = False
    return model, reference, processor


def _finite_tensor(tensor, label):
    import torch

    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"Nonfinite {label}; no optimizer update performed")


def rollout_generation_config(model, processor, args):
    """Fresh sampling policy: pretrained generation penalties must not leak in.

    Qwen2.5-VL's supplied generation_config uses repetition_penalty=1.05.
    Our stored log probabilities are from unmodified model logits, so rollouts
    must instead sample those exact logits. Copy only the special token IDs.
    """
    from transformers import GenerationConfig

    return GenerationConfig(
        max_new_tokens=args.max_completion_tokens,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        num_beams=1,
        num_return_sequences=1,
        use_cache=True,
        bos_token_id=processor.tokenizer.bos_token_id
        or model.generation_config.bos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id
        or processor.tokenizer.eos_token_id,
    )


def generate_rollout(model, prompt_inputs, generation_config, synced_gpus=None):
    """Protect sampling from Transformers 5.x's unconditional model-default merge.

    Transformers 5.8 removed use_model_defaults and fills even an explicit
    GenerationConfig's None fields from the underlying model. Temporarily give
    that exact model the clean defaults too; PEFT delegates generation to it.
    This also blocks custom inherited processors, not only repetition_penalty.
    """
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    original = base_model.generation_config
    try:
        base_model.generation_config = generation_config
        extra = {"synced_gpus": synced_gpus} if synced_gpus is not None else {}
        return model.generate(
            **prompt_inputs, generation_config=generation_config, **extra
        )
    finally:
        base_model.generation_config = original


@contextlib.contextmanager
def fsdp_generation_context(model, mode="root"):
    """Temporarily gather the exact FP32 policy for inference, never gradients.

    In full mode FSDP children are bypassed while all parameters are gathered.
    Restore every forward before leaving summon_full_params. Otherwise child
    forwards would reshard inside the context and corrupt FSDP's invariants.
    All weights retain their training precision; outer autocast is unchanged.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    overrides = []
    with FSDP.summon_full_params(model, recurse=mode == "full", writeback=False):
        try:
            if mode == "full":
                for child in FSDP.fsdp_modules(model):
                    if child is not model:
                        overrides.append((child, child.forward))
                        child.forward = child.module.forward
            yield model.module
        finally:
            for child, original in reversed(overrides):
                child.forward = original


def make_rollouts(
    model, reference, processor, prompt_inputs, row, reward_engine, accelerator, args
):
    import torch
    from accelerate.utils import AutocastKwargs

    unwrapped = accelerator.unwrap_model(model)
    model.eval()
    generated = []
    generation_config = rollout_generation_config(unwrapped, processor, args)
    eos_ids = generation_config.eos_token_id
    autocast_handler = (
        AutocastKwargs(cache_enabled=False)
        if args.fsdp and args.rollout_mode == "full"
        else None
    )
    with torch.no_grad(), accelerator.autocast(autocast_handler=autocast_handler):
        # Gather once for the complete group, never retain a full FP32 reference
        # concurrently. Sequential samples keep just one completion's KV cache.
        generation_context = (
            fsdp_generation_context(model, args.rollout_mode)
            if args.fsdp
            else contextlib.nullcontext(unwrapped)
        )
        with generation_context as actor:
            for start in range(0, args.group_size, args.rollout_batch_size):
                batch_config = copy.deepcopy(generation_config)
                batch_config.num_return_sequences = min(
                    args.rollout_batch_size, args.group_size - start
                )
                # Use Qwen's native multimodal expansion: it expands packed
                # pixel patches and image_grid_thw together for this one image.
                output = generate_rollout(
                    actor,
                    prompt_inputs,
                    batch_config,
                    synced_gpus=args.fsdp and args.rollout_mode == "root",
                )
                for sequence in output.split(1, dim=0):
                    completion = (
                        sequence[:, prompt_inputs["input_ids"].shape[-1] :]
                        .detach()
                        .clone()
                    )
                    generated.append(
                        {
                            "tokens": completion,
                            "mask": completion_mask(completion, eos_ids),
                        }
                    )
        for sample in generated:
            completion, mask = sample["tokens"], sample["mask"]
            inputs = with_completion(prompt_inputs, completion, mask)
            old_logps = (
                response_logps(model, inputs, completion.shape[-1]).detach().clone()
            )
            completion_text = processor.batch_decode(
                completion, skip_special_tokens=True
            )[0]
            components = reward_engine.score(
                completion_text, row["evidence"], row["answer_letter"]
            )
            sample.update(old_logps=old_logps, text=completion_text, rewards=components)
        reference_model = reference if reference is not None else unwrapped
        with reference_policy(reference_model, reference is None):
            for sample in generated:
                inputs = with_completion(
                    prompt_inputs, sample["tokens"], sample["mask"]
                )
                sample["reference_logps"] = (
                    response_logps(reference_model, inputs, sample["tokens"].shape[-1])
                    .detach()
                    .clone()
                )
    rewards = torch.tensor(
        [sample["rewards"]["total"] for sample in generated],
        dtype=torch.float32,
        device=accelerator.device,
    )
    _finite_tensor(rewards, "rewards")
    advantages = group_advantages(rewards)
    for sample, advantage in zip(generated, advantages):
        sample["advantage"] = advantage.detach()
    return generated, rewards


def _checkpoint(
    model,
    processor,
    optimizer,
    scheduler,
    accelerator,
    args,
    cursor,
    config,
    final=False,
):
    """Publish a checkpoint only after every model/state shard is durable."""
    import shutil

    step = cursor["step"]
    output = Path(args.output)
    destination = output / ("final" if final else f"checkpoint-{step}")
    staging = output / (
        ".final.incomplete" if final else f".checkpoint-{step}.incomplete"
    )
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        if destination.exists():
            raise ValueError(
                f"Refusing to replace an existing checkpoint: {destination}"
            )
        if staging.exists():
            shutil.rmtree(staging)  # An unpublished checkpoint from this same run.
        staging.mkdir(parents=True)
        runtime.atomic_json(
            output / "status.json",
            {**cursor, "phase": "checkpoint", "stage": args.stage},
        )
    accelerator.wait_for_everyone()
    state_dict = accelerator.get_state_dict(model) if args.fsdp else None
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        kwargs = {"selected_adapters": ["default"]} if args.tuning == "lora" else {}
        if state_dict is not None:
            kwargs["state_dict"] = state_dict
        unwrapped.save_pretrained(staging, safe_serialization=True, **kwargs)
        processor.save_pretrained(staging)
        runtime.atomic_json(staging / "training_config.json", config)
        for path in staging.iterdir():
            if path.is_file():
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
    del state_dict
    accelerator.wait_for_everyone()
    state = {
        "cursor": cursor,
        "rng": runtime.capture_rng(),
        "scheduler": scheduler.state_dict(),
        "world_size": accelerator.num_processes,
        "rank": accelerator.process_index,
        "optimizer": (
            optimizer.state_dict()
            if args.save_optimizer and (args.fsdp or accelerator.is_main_process)
            else None
        ),
    }
    runtime.atomic_torch_save(
        staging / f"training_state.rank{accelerator.process_index:05d}.pt", state
    )
    del state
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        shards = [
            staging / f"training_state.rank{rank:05d}.pt"
            for rank in range(accelerator.num_processes)
        ]
        if not all(path.is_file() and path.stat().st_size > 0 for path in shards):
            raise RuntimeError(
                "A training-state rank shard is missing; checkpoint remains unpublished"
            )
        runtime.atomic_json(
            staging / "COMPLETE.json",
            {
                "step": step,
                "world_size": accelerator.num_processes,
                "resumable": args.save_optimizer,
                "cursor": cursor,
                "files": {
                    path.name: path.stat().st_size
                    for path in staging.iterdir()
                    if path.is_file()
                },
            },
        )
        os.replace(staging, destination)
        runtime.atomic_json(
            output / "latest_checkpoint.json",
            {"path": str(destination.resolve()), "step": step},
        )
        runtime.retain_checkpoints(
            output, args.keep_checkpoints, protected=[destination]
        )
    accelerator.wait_for_everyone()
    return str(destination)


def _restore_checkpoint(optimizer, scheduler, accelerator, args, config):
    import torch

    path = Path(args.resume_checkpoint)
    saved_config = json.loads((path / "training_config.json").read_text())
    runtime.validate_resume(saved_config, config)
    complete = json.loads((path / "COMPLETE.json").read_text())
    if not complete.get("resumable"):
        raise ValueError(
            "Checkpoint has model weights but no optimizer state; it cannot resume training exactly"
        )
    state = torch.load(
        path / f"training_state.rank{accelerator.process_index:05d}.pt",
        map_location="cpu",
        weights_only=False,
    )
    optimizer_state = state["optimizer"]
    if optimizer_state is None and not args.fsdp:
        optimizer_state = torch.load(
            path / "training_state.rank00000.pt", map_location="cpu", weights_only=False
        )["optimizer"]
    if optimizer_state is None:
        raise ValueError("Optimizer shard missing from a resumable checkpoint")
    optimizer.load_state_dict(optimizer_state)
    scheduler.load_state_dict(state["scheduler"])
    runtime.restore_rng(state["rng"])
    cursor = state["cursor"]
    del state, optimizer_state
    return cursor


def _parameter_probe(model):
    """Probe an actually differentiable tensor to distinguish updates from no-ops."""
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and parameter.grad is not None:
            if (
                parameter.grad.numel()
                and parameter.grad.detach().float().norm().item() > 0
            ):
                # FSDP originals may be empty/local one-dimensional shards.
                # Probe around the largest gradient, without copying a GB-sized
                # root embedding or head parameter for a diagnostic metric.
                index = int(parameter.grad.detach().abs().reshape(-1).argmax())
                start = max(0, index - 16)
                before = (
                    parameter.detach().reshape(-1)[start : start + 32].float().clone()
                )
                return name, parameter, before, start
    return None


def materialize_cpu_weights(model):
    """Detach CPU weights from safetensors/NFS mmap before Hygon H2D copies.

    A same-dtype FP32 checkpoint load may retain file-backed storage. On the
    target DTK runtime its direct hipMemcpyWithStream can stall, whereas the
    BF16-to-FP32 cast during initial SFT already created anonymous CPU storage.
    Clone immediately before FSDP wrapping so only this model needs its full
    anonymous host copy. Repeated references to the same Parameter remain tied.
    """
    import torch

    copied_bytes = 0
    # modules.parameters()/buffers() deduplicate shared objects, preserving ties.
    with torch.no_grad():
        for tensor in list(model.parameters()) + list(model.buffers()):
            if tensor.device.type == "cpu":
                tensor.data = tensor.detach().clone(
                    memory_format=torch.contiguous_format
                )
                copied_bytes += tensor.numel() * tensor.element_size()
    return copied_bytes


def prepare_fsdp_model(model, accelerator, role):
    started = time.time()
    print(
        json.dumps(
            {
                "event": "fsdp_materialize_start",
                "role": role,
                "rank": accelerator.process_index,
            }
        ),
        flush=True,
    )
    materialized = materialize_cpu_weights(model)
    print(
        json.dumps(
            {
                "event": "fsdp_materialize_done",
                "role": role,
                "rank": accelerator.process_index,
                "bytes": materialized,
                "seconds": round(time.time() - started, 2),
            }
        ),
        flush=True,
    )
    wrapped = accelerator.prepare_model(model, evaluation_mode=False)
    print(
        json.dumps(
            {
                "event": "fsdp_wrap_done",
                "role": role,
                "rank": accelerator.process_index,
                "seconds": round(time.time() - started, 2),
            }
        ),
        flush=True,
    )
    return wrapped


def train(args):
    import torch
    from accelerate import Accelerator
    from accelerate.utils import (
        AutocastKwargs,
        DistributedDataParallelKwargs,
        FullyShardedDataParallelPlugin,
        InitProcessGroupKwargs,
        set_seed,
    )
    from .data import load_jsonl

    args.resume_checkpoint = runtime.resolve_resume(args.output, args.resume_checkpoint)
    fsdp_plugin = None
    if args.fsdp:
        from torch.distributed.fsdp import MixedPrecision

        fsdp_plugin = FullyShardedDataParallelPlugin(
            fsdp_version=1,
            sharding_strategy="FULL_SHARD",
            use_orig_params=True,
            auto_wrap_policy="TRANSFORMER_BASED_WRAP",
            transformer_cls_names_to_wrap=[
                "Qwen2_5_VLDecoderLayer",
                "Qwen2_5_VLVisionBlock",
            ],
            # FP32 parameters both when sharded and gathered; BF16 is AMP compute.
            mixed_precision_policy=MixedPrecision(
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.float32,
            ),
            sync_module_states=True,
            forward_prefetch=False,
            backward_prefetch="BACKWARD_PRE",
            limit_all_gathers=True,
            cpu_ram_efficient_loading=False,
            state_dict_type="FULL_STATE_DICT",
            activation_checkpointing=args.gradient_checkpointing,
        )
    # Accumulation is explicit below: one optimizer window has an exact global
    # valid-example count, including partial tails. Never let Accelerate pad the
    # dataset or divide a final partial window by the configured accumulation.
    handlers = [
        DistributedDataParallelKwargs(find_unused_parameters=False),
        InitProcessGroupKwargs(timeout=timedelta(minutes=60)),
    ]
    if args.fsdp and args.stage == "rl" and args.rollout_mode == "full":
        # Also configure the prepared model's forward decorator: it owns its
        # own autocast context and must not re-enable a full 15-GiB BF16 cache
        # inside the cache-disabled outer generation scope.
        handlers.append(AutocastKwargs(cache_enabled=False))
    accelerator = Accelerator(
        mixed_precision={"fp32": "no", "bf16": "bf16", "fp16": "fp16"}[args.dtype],
        gradient_accumulation_steps=1,
        fsdp_plugin=fsdp_plugin,
        kwargs_handlers=handlers,
    )
    distributed_type = str(accelerator.distributed_type).split(".")[-1]
    if distributed_type not in {"NO", "MULTI_GPU", "MULTI_CPU", "FSDP"}:
        raise ValueError(
            "Supported execution modes are single-device, DDP, and --fsdp FSDP1"
        )
    if args.fsdp and (distributed_type != "FSDP" or accelerator.num_processes < 2):
        raise ValueError(
            "--fsdp requires torchrun with at least two ranks and ACCELERATE_USE_FSDP=true"
        )
    if distributed_type == "FSDP" and not args.fsdp:
        raise ValueError("Set --fsdp explicitly when launching in FSDP mode")
    set_seed(args.seed, device_specific=True)
    output = Path(args.output)
    rows = []
    for row in load_jsonl(args.data):
        rows.append(row)
        if args.max_examples and len(rows) >= args.max_examples:
            break
    if not rows:
        raise ValueError("Prepared training JSONL is empty")
    sft_costs = None
    if args.stage == "sft" and (args.sft_window_balance or args.sft_benchmark_balance):
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        sft_costs = []
        for row in rows:
            height, width = smart_resize(
                row["image_height"],
                row["image_width"],
                factor=28,
                min_pixels=args.min_image_tokens * 784,
                max_pixels=args.max_image_tokens * 784,
            )
            text_characters = (
                len(row["response"])
                + len(row["question"])
                + sum(len(x) for x in row["choices"].values())
            )
            sft_costs.append(height * width // 784 + text_characters / 4)
    if args.stage == "sft" and any(not row.get("response") for row in rows):
        raise ValueError("Every SFT row must contain an approved nonempty response")
    total_steps = args.max_steps or (
        runtime.planned_sft_steps(
            len(rows),
            accelerator.num_processes,
            args.gradient_accumulation_steps,
            args.epochs,
        )
        if args.stage == "sft"
        else 1000
    )
    data_sha256 = runtime.file_sha256(args.data)
    if args.resume_checkpoint:
        saved = json.loads(
            (Path(args.resume_checkpoint) / "training_config.json").read_text()
        )
        identity = {
            **vars(args),
            "world_size": accelerator.num_processes,
            "data_sha256": data_sha256,
            "dataset_examples": len(rows),
            "effective_steps": total_steps,
        }
        runtime.validate_resume(saved, identity)
        complete = json.loads(
            (Path(args.resume_checkpoint) / "COMPLETE.json").read_text()
        )
        if complete["step"] == total_steps:
            # A completed run is already its own successful resume, including
            # model-only finals. Do not load 31 GiB of weights or overwrite final.
            completed_epochs = complete["cursor"]["epoch"] + int(
                complete["cursor"]["offset"] == len(rows)
            )
            if args.stage == "sft" and not args.max_steps:
                if (
                    complete["cursor"]["examples_seen"] != len(rows) * args.epochs
                    or completed_epochs != args.epochs
                ):
                    raise ValueError(
                        "Completed SFT checkpoint fails exact epoch coverage validation"
                    )
            if accelerator.is_main_process:
                runtime.atomic_json(
                    output / "status.json",
                    {
                        **complete["cursor"],
                        "phase": "complete",
                        "stage": args.stage,
                        "target_steps": total_steps,
                        "dataset_examples": len(rows),
                        "checkpoint": args.resume_checkpoint,
                        "weights_saved": True,
                        "data_sha256": data_sha256,
                        "completed_epochs": completed_epochs,
                    },
                )
                print(
                    json.dumps(
                        {
                            "event": "already_complete",
                            "step": total_steps,
                            "checkpoint": args.resume_checkpoint,
                        }
                    ),
                    flush=True,
                )
            accelerator.end_training()
            return
    if accelerator.is_main_process:
        runtime.atomic_json(
            output / "status.json",
            {
                "phase": "loading_models",
                "stage": args.stage,
                "target_steps": total_steps,
                "dataset_examples": len(rows),
            },
        )
    model, reference, processor = load_models(args, accelerator)
    global_trainable_parameters = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    global_total_parameters = sum(p.numel() for p in model.parameters())
    # Record decay eligibility while original dimensions still exist. FSDP later
    # exposes one-dimensional local shards even for original matrices.
    for name, parameter in model.named_parameters():
        parameter._interactr1_decay = (
            parameter.ndim >= 2
            and not name.endswith("bias")
            and "norm" not in name.lower()
        )
    if args.stage == "sft":
        maximum = 0
        total_response_tokens = 0
        for start in range(0, len(rows), 64):
            batch = processor.tokenizer(
                [
                    row["response"] + processor.tokenizer.eos_token
                    for row in rows[start : start + 64]
                ],
                add_special_tokens=False,
            )["input_ids"]
            lengths = [len(item) for item in batch]
            maximum = max(maximum, max(lengths))
            total_response_tokens += sum(lengths)
        if maximum > args.max_completion_tokens:
            raise ValueError(
                f"Approved SFT responses need {maximum} tokens; --max-completion-tokens={args.max_completion_tokens}. Increase the explicit limit; no examples were truncated or trained."
            )
        if accelerator.is_main_process:
            runtime.atomic_json(
                output / "token_preflight.json",
                {
                    "examples": len(rows),
                    "max_response_tokens": maximum,
                    "total_response_tokens": total_response_tokens,
                },
            )
    if args.fsdp:
        model = prepare_fsdp_model(model, accelerator, "policy")
        if reference is not None:
            reference = prepare_fsdp_model(reference, accelerator, "reference")
            reference.eval()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p for p in trainable if getattr(p, "_interactr1_decay", False)
                ],
                "weight_decay": args.weight_decay,
            },
            {
                "params": [
                    p for p in trainable if not getattr(p, "_interactr1_decay", False)
                ],
                "weight_decay": 0.0,
            },
        ],
        lr=args.learning_rate,
    )

    def lr_factor(update):
        return runtime.learning_rate_factor(
            update, total_steps, args.scheduler, args.warmup_steps
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    if args.fsdp:
        optimizer = accelerator.prepare(optimizer)
    else:
        model, optimizer = accelerator.prepare(model, optimizer)
    config = {
        **vars(args),
        "upstream_commit": UPSTREAM_COMMIT,
        "data_sha256": data_sha256,
        "full_generation_amp_cache": (
            False if args.fsdp and args.rollout_mode == "full" else None
        ),
        "effective_steps": total_steps,
        "dataset_examples": len(rows),
        "trainable_parameters": global_trainable_parameters,
        "total_parameters": global_total_parameters,
        "local_optimizer_parameters": sum(p.numel() for p in trainable),
        "parameter_storage_dtypes": sorted({str(p.dtype) for p in trainable}),
        "world_size": accelerator.num_processes,
        "optimizer_state_format": "per_rank",
    }
    print(
        json.dumps(
            {
                "event": "model_prepared",
                "rank": accelerator.process_index,
                **{
                    key: config[key]
                    for key in (
                        "stage",
                        "world_size",
                        "trainable_parameters",
                        "total_parameters",
                        "local_optimizer_parameters",
                        "parameter_storage_dtypes",
                    )
                },
            }
        ),
        flush=True,
    )
    engine = None
    if args.stage == "rl":
        from .rewards import RewardEngine

        engine = RewardEngine(
            spacy_model=args.spacy_model, iou_threshold=args.iou_threshold
        )
    cursor = {
        "step": 0,
        "epoch": 0,
        "offset": 0,
        "examples_seen": 0,
        "sample_visits": 0,
        "elapsed_seconds": 0.0,
    }
    if args.resume_checkpoint:
        cursor = _restore_checkpoint(optimizer, scheduler, accelerator, args, config)
    if accelerator.is_main_process:
        runtime.atomic_json(output / "run_config.json", config)
        if args.resume_checkpoint:
            runtime.truncate_step_logs(output, cursor["step"])
    optimizer.zero_grad(set_to_none=True)
    session_start = time.time()
    previous_elapsed = cursor["elapsed_seconds"]
    checkpoint_path = args.resume_checkpoint
    last_checkpoint_step = cursor["step"]
    cached_epoch, order = None, None
    while cursor["step"] < total_steps:
        if cursor["offset"] >= len(rows):
            cursor["epoch"] += 1
            cursor["offset"] = 0
        if (
            not args.max_steps
            and args.stage == "sft"
            and cursor["epoch"] >= args.epochs
        ):
            raise RuntimeError(
                "Epoch plan exhausted before the planned optimizer count"
            )
        if cached_epoch != cursor["epoch"]:
            order = runtime.epoch_order(
                len(rows),
                args.seed,
                0 if args.sft_benchmark_batches else cursor["epoch"],
            )
            cached_epoch = cursor["epoch"]
        window = runtime.plan_window(
            order,
            cursor["offset"],
            accelerator.num_processes,
            accelerator.process_index,
            args.gradient_accumulation_steps,
        )
        window_balanced = args.stage == "sft" and (
            args.sft_window_balance
            or (args.sft_benchmark_balance and cursor["step"] % 2 == 1)
        )
        if window_balanced:
            window = runtime.balanced_window(
                order,
                cursor["offset"],
                accelerator.num_processes,
                accelerator.process_index,
                args.gradient_accumulation_steps,
                sft_costs,
            )
        if accelerator.is_main_process:
            runtime.atomic_json(
                output / "status.json",
                {
                    **cursor,
                    "phase": "rollout" if args.stage == "rl" else "training",
                    "stage": args.stage,
                    "target_steps": total_steps,
                    "dataset_examples": len(rows),
                    "checkpoint": checkpoint_path,
                    "rollout_mode": args.rollout_mode,
                },
            )
        examples = []
        preparation_started = time.perf_counter()
        for row_index, valid in window["slots"]:
            row = rows[row_index]
            prompt = processor_inputs(row, processor, accelerator.device, args)
            if args.stage == "rl":
                rollouts, rewards = make_rollouts(
                    model, reference, processor, prompt, row, engine, accelerator, args
                )
                examples.append((row, valid, prompt, rollouts, rewards))
            else:
                tokens = processor.tokenizer(
                    row["response"] + processor.tokenizer.eos_token,
                    add_special_tokens=False,
                    return_tensors="pt",
                )["input_ids"].to(accelerator.device)
                examples.append((row, valid, prompt, tokens, None))
        input_preparation_seconds = time.perf_counter() - preparation_started
        if (
            args.sft_benchmark_batches
            and not args.sft_benchmark_balance
            and cursor["step"] == 0
        ):
            from .batching import batch_sft_inputs

            model.eval()
            with torch.no_grad(), accelerator.autocast():
                separate = torch.stack(
                    [
                        -response_logps(
                            model, with_completion(item[2], item[3]), item[3].shape[-1]
                        ).mean()
                        for item in examples
                    ]
                )
                packed, targets, response_mask = batch_sft_inputs(
                    examples, processor.tokenizer.pad_token_id
                )
                values = response_logps(model, packed, targets.shape[-1])
                together = -(values * response_mask).sum(-1) / response_mask.sum(-1)
                error = (separate - together).abs().max()
                passed = (
                    int(
                        accelerator.reduce(
                            torch.tensor(
                                int(float(error) < 0.02), device=accelerator.device
                            ),
                            reduction="sum",
                        )
                    )
                    == accelerator.num_processes
                )
                if not passed:
                    raise ValueError(
                        "Qwen multimodal batched and separate per-example losses differ beyond BF16 tolerance"
                    )
                errors = accelerator.gather(error.reshape(1)).tolist()
            if accelerator.is_main_process:
                runtime.atomic_json(
                    output / "batch_parity.json",
                    {
                        "per_rank_loss_max_absolute_error": errors,
                        "tolerance": 0.02,
                        "passed": True,
                        "same_examples_and_token_mean": True,
                    },
                )
            del packed, targets, response_mask, values, separate, together
        iterations = args.policy_iterations if args.stage == "rl" else 1
        for policy_iteration in range(iterations):
            model.train()
            statistics = {"loss": 0.0}
            if args.stage == "sft":
                statistics["sft_window_balanced"] = float(window_balanced)
            scale = accelerator.num_processes / window["valid_global"]
            learning_rate = optimizer.param_groups[0]["lr"]
            batch_losses = None
            optimization_started = time.perf_counter()
            desired_sft_batch = (
                1
                if args.sft_benchmark_balance
                else (
                    1 + cursor["step"] % 2
                    if args.sft_benchmark_batches
                    else args.sft_microbatch_size
                )
            )
            if args.stage == "sft" and desired_sft_batch == 2:
                from .batching import batch_sft_inputs, padded_sft_tokens

                # Every rank must make the same number of FSDP forward/backward
                # calls. A single oversized rank makes all ranks fall back.
                fits = (
                    len(examples) == 2
                    and padded_sft_tokens(examples) <= args.sft_batch_token_budget
                )
                decision = torch.tensor(int(fits), device=accelerator.device)
                fits = (
                    int(accelerator.reduce(decision, reduction="sum"))
                    == accelerator.num_processes
                )
                if fits:
                    packed, targets, response_mask = batch_sft_inputs(
                        examples, processor.tokenizer.pad_token_id
                    )
                    offload = (
                        torch.autograd.graph.save_on_cpu(pin_memory=True)
                        if args.activation_offload
                        else contextlib.nullcontext()
                    )
                    with accelerator.autocast(), offload:
                        logps = response_logps(model, packed, targets.shape[-1])
                        batch_losses = -(logps * response_mask).sum(
                            -1
                        ) / response_mask.sum(-1)
                        validity = torch.tensor(
                            [float(item[1]) for item in examples],
                            device=accelerator.device,
                        )
                        batch_loss = (batch_losses * validity).sum() * scale
                    _finite_tensor(batch_loss, "batched SFT loss")
                    accelerator.backward(batch_loss)
                statistics["sft_microbatch_size"] = 2.0 if fits else 1.0
            elif args.stage == "sft":
                statistics["sft_microbatch_size"] = 1.0
            for sample_index, (row, valid, prompt, samples, rewards) in enumerate(
                examples
            ):
                weight = scale if valid else 0.0
                statistics["prompt_tokens"] = (
                    statistics.get("prompt_tokens", 0.0)
                    + prompt["input_ids"].shape[-1] * weight
                )
                if "image_grid_thw" in prompt:
                    statistics["image_tokens"] = (
                        statistics.get("image_tokens", 0.0)
                        + float(prompt["image_grid_thw"].prod(dim=-1).sum())
                        / 4
                        * weight
                    )
                offload = (
                    torch.autograd.graph.save_on_cpu(pin_memory=True)
                    if args.activation_offload
                    else contextlib.nullcontext()
                )
                if args.stage == "sft":
                    if batch_losses is None:
                        with accelerator.autocast(), offload:
                            logps = response_logps(
                                model,
                                with_completion(prompt, samples),
                                samples.shape[-1],
                            )
                            loss = -logps.mean()
                        _finite_tensor(loss, "SFT loss")
                        accelerator.backward(loss * weight)
                    else:
                        loss = batch_losses[sample_index]
                    statistics["loss"] += float(loss.detach()) * weight
                    statistics["completion_tokens"] = (
                        statistics.get("completion_tokens", 0)
                        + samples.shape[-1] * weight
                    )
                else:
                    for key, value in {
                        "reward": float(rewards.mean()),
                        "reward_std": float(rewards.std(correction=1)),
                        "zero_advantage_group": float(rewards.std(correction=1) < 1e-8),
                    }.items():
                        statistics[key] = statistics.get(key, 0.0) + value * weight
                    for sample in samples:
                        offload = (
                            torch.autograd.graph.save_on_cpu(pin_memory=True)
                            if args.activation_offload
                            else contextlib.nullcontext()
                        )
                        with accelerator.autocast(), offload:
                            logps = response_logps(
                                model,
                                with_completion(
                                    prompt, sample["tokens"], sample["mask"]
                                ),
                                sample["tokens"].shape[-1],
                            )
                            loss, metrics = grpo_objective(
                                logps,
                                sample["old_logps"],
                                sample["reference_logps"],
                                sample["advantage"],
                                sample["mask"],
                                args.beta,
                                args.clip_epsilon,
                            )
                        _finite_tensor(loss, "GRPO loss")
                        accelerator.backward(loss * weight / len(samples))
                        statistics["loss"] += (
                            float(loss.detach()) * weight / len(samples)
                        )
                        statistics["completion_tokens"] = statistics.get(
                            "completion_tokens", 0.0
                        ) + float(sample["mask"].sum()) * weight / len(samples)
                        for key, value in metrics.items():
                            statistics[key] = statistics.get(key, 0.0) + float(
                                value
                            ) * weight / len(samples)
                        for key, value in sample["rewards"].items():
                            statistics[f"reward/{key}"] = statistics.get(
                                f"reward/{key}", 0.0
                            ) + float(value) * weight / len(samples)
            grad_norm = accelerator.clip_grad_norm_(trainable, args.max_grad_norm)
            _finite_tensor(grad_norm, "gradient norm")
            probe = _parameter_probe(model)
            optimizer.step()
            if accelerator.optimizer_step_was_skipped:
                raise FloatingPointError(
                    "Optimizer update was skipped; resume the last durable checkpoint instead of counting a no-op"
                )
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimization_seconds = time.perf_counter() - optimization_started
            cursor["step"] += 1
            cursor["sample_visits"] += window["valid_global"]
            if policy_iteration == 0:
                cursor["examples_seen"] += window["valid_global"]
            cursor["elapsed_seconds"] = previous_elapsed + time.time() - session_start
            averaged = {}
            for key, value in statistics.items():
                averaged[key] = float(
                    accelerator.reduce(
                        torch.tensor(value, device=accelerator.device), reduction="mean"
                    )
                )
            averaged.update(
                **cursor,
                stage=args.stage,
                learning_rate=learning_rate,
                input_preparation_seconds=input_preparation_seconds,
                optimization_seconds=optimization_seconds,
                epoch_fraction=cursor["epoch"] + window["next_offset"] / len(rows),
                next_learning_rate=scheduler.get_last_lr()[0],
                grad_norm=float(grad_norm),
                global_examples_this_update=window["valid_global"],
                optimizer_step_skipped=False,
                parameter_probe_delta_l2=(
                    float(
                        (
                            probe[1]
                            .detach()
                            .reshape(-1)[probe[3] : probe[3] + probe[2].numel()]
                            .float()
                            - probe[2]
                        ).norm()
                    )
                    if probe
                    else 0.0
                ),
                parameter_probe_name=probe[0] if probe else None,
            )
            if torch.cuda.is_available():
                memory = torch.tensor(
                    [
                        torch.cuda.max_memory_allocated() / 2**30,
                        torch.cuda.max_memory_reserved() / 2**30,
                    ],
                    device=accelerator.device,
                )
                averaged["peak_memory_gib_by_rank"] = (
                    accelerator.gather(memory).reshape(-1, 2).tolist()
                )
            raw_optimizer = getattr(optimizer, "optimizer", optimizer)
            averaged["optimizer_state_dtypes"] = sorted(
                {
                    str(value.dtype)
                    for state in raw_optimizer.state.values()
                    for key, value in state.items()
                    if key != "step" and isinstance(value, torch.Tensor)
                }
            )
            if accelerator.is_main_process:
                line = json.dumps(averaged, ensure_ascii=False, allow_nan=False)
                print(line, flush=True)
                with (output / "metrics.jsonl").open("a") as stream:
                    stream.write(line + "\n")
                if args.stage == "rl" and args.save_rollouts:
                    with (output / "rollouts.jsonl").open("a") as stream:
                        for row, valid, _, samples, _ in examples:
                            if valid:
                                for sample in samples:
                                    stream.write(
                                        json.dumps(
                                            {
                                                "step": cursor["step"],
                                                "qa_id": row.get("qa_id"),
                                                "policy_iteration": policy_iteration,
                                                "completion": sample["text"],
                                                "rewards": sample["rewards"],
                                            },
                                            ensure_ascii=False,
                                        )
                                        + "\n"
                                    )
                runtime.atomic_json(
                    output / "status.json",
                    {
                        **averaged,
                        "phase": "training",
                        "target_steps": total_steps,
                        "checkpoint": checkpoint_path,
                        "estimated_remaining_seconds": (total_steps - cursor["step"])
                        * cursor["elapsed_seconds"]
                        / cursor["step"],
                    },
                )
            if cursor["step"] >= total_steps:
                break
        # Checkpoint only at rollout-window boundaries, so no sampled group is
        # regenerated midway through its policy iterations when resuming.
        cursor["offset"] = window["next_offset"]
        del examples
        if (
            args.save_every
            and cursor["step"] - last_checkpoint_step >= args.save_every
            and cursor["step"] < total_steps
        ):
            checkpoint_path = _checkpoint(
                model,
                processor,
                optimizer,
                scheduler,
                accelerator,
                args,
                cursor,
                config,
            )
            last_checkpoint_step = cursor["step"]
    if (
        args.stage == "sft"
        and not args.max_steps
        and cursor["examples_seen"] != len(rows) * args.epochs
    ):
        raise RuntimeError(
            "SFT epoch coverage mismatch: refusing to mark the run complete"
        )
    if args.save_final:
        checkpoint_path = _checkpoint(
            model,
            processor,
            optimizer,
            scheduler,
            accelerator,
            args,
            cursor,
            config,
            final=True,
        )
    if accelerator.is_main_process:
        runtime.atomic_json(
            output / "status.json",
            {
                **cursor,
                "phase": "complete",
                "stage": args.stage,
                "target_steps": total_steps,
                "dataset_examples": len(rows),
                "checkpoint": checkpoint_path,
                "completed_epochs": cursor["epoch"]
                + int(cursor["offset"] == len(rows)),
                "weights_saved": args.save_final,
                "data_sha256": data_sha256,
            },
        )
    accelerator.end_training()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["sft", "rl"], required=True)
    parser.add_argument("--model", required=True, help="Base Qwen2.5-VL path")
    parser.add_argument("--data", required=True, help="Prepared train-only JSONL")
    parser.add_argument("--output", required=True)
    parser.add_argument("--sft-checkpoint", help="SFT final directory; required for RL")
    parser.add_argument("--tuning", choices=["full", "lora"], default="full")
    parser.add_argument(
        "--fsdp",
        action="store_true",
        help="Full-parameter native FSDP1 FULL_SHARD; launch with torchrun",
    )
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument(
        "--attention", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa"
    )
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument(
        "--weight-decay",
        type=float,
        help="Default: SFT 0, RL 0.01; norms and biases never decay",
    )
    parser.add_argument(
        "--scheduler",
        choices=["constant", "linear", "cosine"],
        help="Default: SFT linear, RL cosine",
    )
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--max-grad-norm", type=float, default=5.0)
    parser.add_argument(
        "--gradient-accumulation-steps", type=int, help="Default: SFT 2, RL 1"
    )
    parser.add_argument(
        "--sft-microbatch-size",
        type=int,
        choices=[1, 2],
        default=1,
        help="Fuse the existing two local SFT slots; global optimizer batch stays unchanged",
    )
    parser.add_argument(
        "--sft-batch-token-budget",
        type=int,
        default=18000,
        help="Maximum padded total tokens for fused SFT; larger windows fall back on all ranks",
    )
    parser.add_argument(
        "--sft-benchmark-batches",
        action="store_true",
        help="Profile-only alternating single/fused updates; requires no saved final model",
    )
    parser.add_argument(
        "--sft-window-balance",
        action="store_true",
        help="Redistribute only the existing optimizer window's samples across synchronized microsteps",
    )
    parser.add_argument(
        "--sft-benchmark-balance",
        action="store_true",
        help="Profile only: alternate original and balanced sample assignment with the same global batch",
    )
    parser.add_argument(
        "--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--max-image-tokens", type=int, default=16384)
    parser.add_argument("--min-image-tokens", type=int, default=4)
    parser.add_argument("--max-prompt-tokens", type=int, default=18000)
    parser.add_argument("--max-completion-tokens", type=int, default=1024)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument(
        "--rollout-mode",
        choices=["root", "full"],
        default="root",
        help="FSDP generation: root retains layer sharding; full gathers the exact policy once per group",
    )
    parser.add_argument(
        "--rollout-batch-size",
        type=int,
        default=1,
        help="Native Qwen generation batch within each group; profile 2/4 at the full image limit before increasing",
    )
    parser.add_argument(
        "--activation-offload", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--policy-iterations",
        type=int,
        default=1,
        help="Updates on each fixed rollout group",
    )
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="RL currently requires 1.0 for exact behavior log probabilities",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="RL currently requires 1.0 (untruncated sampling)",
    )
    parser.add_argument("--iou-threshold", type=float, default=0.7)
    parser.add_argument("--spacy-model", default="en_core_web_sm")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    parser.add_argument(
        "--resume-checkpoint", help="Complete checkpoint path or 'latest' in --output"
    )
    parser.add_argument(
        "--save-final", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--save-optimizer", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--save-rollouts", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--local-files-only", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.weight_decay is None:
        args.weight_decay = 0.01 if args.stage == "rl" else 0.0
    if args.scheduler is None:
        args.scheduler = "cosine" if args.stage == "rl" else "linear"
    if args.gradient_accumulation_steps is None:
        args.gradient_accumulation_steps = 1 if args.stage == "rl" else 2
    if args.fsdp and args.tuning != "full":
        parser.error(
            "--fsdp is for full-parameter training; omit it for the separate LoRA ablation"
        )
    if args.stage == "rl" and not args.sft_checkpoint:
        parser.error(
            "--sft-checkpoint is required for RL; the reference must be the frozen SFT policy"
        )
    if args.stage == "rl" and (args.temperature != 1.0 or args.top_p != 1.0):
        parser.error(
            "RL requires --temperature 1 --top-p 1: stored behavior log probabilities use the untempered, untruncated policy"
        )
    if args.group_size < 2 or args.policy_iterations < 1:
        parser.error("--group-size must be >= 2 and --policy-iterations >= 1")
    if args.rollout_batch_size < 1 or args.rollout_batch_size > args.group_size:
        parser.error("Require 1 <= --rollout-batch-size <= --group-size")
    if args.keep_checkpoints < 1 or args.save_every < 0 or args.warmup_steps < 0:
        parser.error(
            "Checkpoint retention must be positive; save interval and warmup cannot be negative"
        )
    if args.min_image_tokens < 1 or args.max_image_tokens < args.min_image_tokens:
        parser.error("Require 1 <= min image tokens <= max image tokens")
    if args.gradient_accumulation_steps < 1 or (
        args.max_steps is not None and args.max_steps < 1
    ):
        parser.error("Gradient accumulation and max steps must be positive")
    if args.sft_microbatch_size == 2 and args.gradient_accumulation_steps != 2:
        parser.error(
            "Fused SFT currently requires exactly two existing accumulation slots"
        )
    if args.sft_batch_token_budget < 1:
        parser.error("SFT batch token budget must be positive")
    if args.sft_benchmark_batches and (
        args.stage != "sft" or args.save_final or args.save_every or not args.max_steps
    ):
        parser.error(
            "Batch benchmark requires SFT, explicit max steps, --no-save-final and --save-every 0"
        )
    if args.sft_benchmark_balance and not args.sft_benchmark_batches:
        parser.error("Balance benchmark requires --sft-benchmark-batches safety checks")
    return args


if __name__ == "__main__":
    import faulthandler
    import signal
    import traceback

    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    arguments = parse_args()
    try:
        train(arguments)
    except Exception as error:
        failure = {
            "phase": "failed",
            "stage": arguments.stage,
            "rank": int(os.environ.get("RANK", "0")),
            "pid": os.getpid(),
            "error": str(error),
            "error_type": type(error).__name__,
            "traceback": traceback.format_exc(),
            "max_image_tokens": arguments.max_image_tokens,
            "rollout_mode": arguments.rollout_mode,
            "resume_checkpoint": arguments.resume_checkpoint,
        }
        runtime.atomic_json(
            Path(arguments.output) / f"failure.rank{failure['rank']:05d}.json", failure
        )
        if failure["rank"] == 0:
            status_path = Path(arguments.output) / "status.json"
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            runtime.atomic_json(status_path, {**status, **failure})
        raise
