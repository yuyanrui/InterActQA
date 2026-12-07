"""Algorithm checks; run with PYTHONPATH=training python -m unittest discover -s training/tests."""

import math
import contextlib
import io
import importlib.util
import os
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None

from training.interactr1.train import (
    completion_mask,
    group_advantages,
    grpo_objective,
    selected_logps,
    with_completion,
    response_logps,
    reference_policy,
    parse_args,
    rollout_generation_config,
    generate_rollout,
    fsdp_generation_context,
    materialize_cpu_weights,
    _restore_checkpoint,
)
from training.interactr1 import runtime


@unittest.skipIf(
    torch is None, "PyTorch is required (install the training dependencies)"
)
class GRPOTests(unittest.TestCase):
    def test_cpu_materialization_preserves_values_dtype_and_parameter_ties(self):
        model = torch.nn.Module()
        model.left = torch.nn.Linear(4, 4, bias=False)
        model.right = torch.nn.Linear(4, 4, bias=False)
        model.right.weight = model.left.weight
        model.register_buffer("offset", torch.arange(4, dtype=torch.float32))
        weight = model.left.weight.detach().clone()
        original_pointer = model.left.weight.data_ptr()
        buffer_pointer = model.offset.data_ptr()
        copied = materialize_cpu_weights(model)
        self.assertIs(model.left.weight, model.right.weight)
        self.assertNotEqual(model.left.weight.data_ptr(), original_pointer)
        self.assertNotEqual(model.offset.data_ptr(), buffer_pointer)
        torch.testing.assert_close(model.left.weight, weight, rtol=0, atol=0)
        self.assertEqual(model.left.weight.dtype, torch.float32)
        self.assertTrue(model.left.weight.requires_grad)
        self.assertEqual(copied, (16 + 4) * 4)

    def test_partial_world_batch_and_accumulation_mean_gradient(self):
        # Reproduce the FSDP average of local accumulated gradients, including
        # a tail with fewer valid examples than there are ranks.
        for length in (1, 3, 9, 17):
            order = list(range(length))
            offset = 0
            while offset < length:
                gradients = []
                for rank in range(8):
                    window = runtime.plan_window(order, offset, 8, rank, 2)
                    parameter = torch.nn.Parameter(torch.tensor(1.0))
                    for index, valid in window["slots"]:
                        weight = 8 / window["valid_global"] if valid else 0
                        ((index + 1) * parameter * weight).backward()
                    gradients.append(parameter.grad.item())
                expected = (
                    sum(index + 1 for index in order[offset : window["next_offset"]])
                    / window["valid_global"]
                )
                self.assertAlmostEqual(sum(gradients) / 8, expected, places=5)
                offset = window["next_offset"]

    def test_rng_and_optimizer_scheduler_resume_reproduce_next_update(self):
        import numpy as np

        torch.manual_seed(7)
        random.seed(7)
        np.random.seed(7)
        parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        optimizer = torch.optim.AdamW([parameter], lr=0.01, weight_decay=0.01)
        factor = lambda update: runtime.learning_rate_factor(update, 10, "cosine")
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        for _ in range(3):
            parameter.square().sum().backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            runtime.atomic_torch_save(
                path,
                {
                    "weights": parameter.detach(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng": runtime.capture_rng(),
                },
            )
            expected_random = (random.random(), np.random.rand(), torch.rand(1))
            parameter.square().sum().backward()
            optimizer.step()
            scheduler.step()
            expected = parameter.detach().clone()
            state = torch.load(path, weights_only=False)
            restored = torch.nn.Parameter(state["weights"].clone())
            restored_optimizer = torch.optim.AdamW(
                [restored], lr=0.01, weight_decay=0.01
            )
            restored_scheduler = torch.optim.lr_scheduler.LambdaLR(
                restored_optimizer, factor
            )
            restored_optimizer.load_state_dict(state["optimizer"])
            restored_scheduler.load_state_dict(state["scheduler"])
            runtime.restore_rng(state["rng"])
            self.assertEqual(random.random(), expected_random[0])
            self.assertEqual(np.random.rand(), expected_random[1])
            torch.testing.assert_close(
                torch.rand(1), expected_random[2], rtol=0, atol=0
            )
            restored.square().sum().backward()
            restored_optimizer.step()
            restored_scheduler.step()
            torch.testing.assert_close(restored, expected, rtol=0, atol=0)
            self.assertEqual(restored_scheduler.get_last_lr(), scheduler.get_last_lr())

    def test_first_eos_included_and_multiple_eos(self):
        tokens = torch.tensor([[2, 7, 9, 0], [2, 3, 4, 5], [8, 0, 0, 0]])
        self.assertEqual(
            completion_mask(tokens, [7, 8]).tolist(),
            [[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]],
        )

    def test_flat_groups_have_no_nan_or_policy_gradient(self):
        advantage = group_advantages(torch.tensor([2.0, 2.0, 2.0, 2.0]))
        self.assertTrue(torch.equal(advantage, torch.zeros(4)))
        logps = torch.tensor([[-1.0, -2.0]], requires_grad=True)
        loss, _ = grpo_objective(
            logps, logps.detach(), logps.detach(), advantage[0], torch.ones_like(logps)
        )
        loss.backward()
        self.assertEqual(logps.grad.abs().sum().item(), 0.0)

    def test_group_normalization_is_sample_std(self):
        rewards = torch.tensor([1.0, 2.0, 3.0])
        advantage = group_advantages(rewards)
        torch.testing.assert_close(advantage, torch.tensor([-1, 0, 1]) / 1.0001)

    def test_positive_and_negative_advantage_clipping(self):
        # Positive gain is capped above 1+epsilon; negative gain below 1-epsilon.
        for ratio, advantage, expected in [(1.5, 2.0, -2.4), (0.5, -2.0, 1.6)]:
            logps = torch.tensor([[math.log(ratio)]], requires_grad=True)
            old = torch.zeros_like(logps)
            loss, metrics = grpo_objective(
                logps, old, logps.detach(), advantage, torch.ones_like(logps), beta=0
            )
            self.assertAlmostEqual(loss.item(), expected, places=5)
            loss.backward()
            self.assertEqual(logps.grad.item(), 0.0)
            self.assertEqual(metrics["clip_fraction"].item(), 1.0)

    def test_old_probabilities_stay_fixed_after_update(self):
        current = torch.nn.Parameter(torch.tensor([[-1.0]]))
        old = current.detach().clone()
        reference = old.clone()
        optimizer = torch.optim.SGD([current], lr=0.1)
        losses = []
        for _ in range(2):
            loss, _ = grpo_objective(
                current, old, reference, 1.0, torch.ones_like(current), beta=0
            )
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        self.assertEqual(old.item(), -1.0)
        self.assertLess(losses[1], losses[0])
        self.assertGreater(current.item(), -1.0)

    def test_reference_kl_zero_at_sft_and_masks_padding(self):
        current = torch.tensor([[-2.0, 100.0]], requires_grad=True)
        reference = torch.tensor([[-2.0, -100.0]])
        loss, metrics = grpo_objective(
            current, current.detach(), reference, 0.0, torch.tensor([[1.0, 0.0]])
        )
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(metrics["kl"].item(), 0.0)

    def test_chunked_probabilities_match_dense_and_gradients(self):
        torch.manual_seed(3)
        logits = torch.randn(1, 9, 17, requires_grad=True)
        targets = torch.randint(0, 17, (1, 9))
        dense = logits.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        chunked = selected_logps(logits, targets, chunk_size=2)
        torch.testing.assert_close(chunked, dense)
        chunked.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_visual_patches_not_replicated_and_prompt_not_supervised(self):
        pixels = torch.randn(4, 3)
        prompt = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "mm_token_type_ids": torch.tensor([[0, 1, 1]]),
            "pixel_values": pixels,
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        }
        combined = with_completion(prompt, torch.tensor([[4, 5]]))
        self.assertIs(combined["pixel_values"], pixels)
        self.assertEqual(combined["input_ids"].tolist(), [[1, 2, 3, 4, 5]])
        self.assertEqual(combined["mm_token_type_ids"].tolist(), [[0, 1, 1, 0, 0]])
        self.assertEqual(prompt["input_ids"].tolist(), [[1, 2, 3]])

        class Model:
            def __call__(self, **kwargs):
                self.kwargs = kwargs
                self.logits = torch.zeros(
                    1, kwargs["logits_to_keep"], 8, requires_grad=True
                )
                return type("Output", (), {"logits": self.logits})()

        model = Model()
        logps = response_logps(model, combined, 2)
        (-logps.mean()).backward()
        self.assertEqual(model.kwargs["logits_to_keep"], 3)
        self.assertEqual(logps.shape, (1, 2))
        self.assertEqual(model.logits.grad[0, -1].abs().sum().item(), 0)
        self.assertLess(model.logits.grad[0, 0, 4].item(), 0)
        self.assertLess(model.logits.grad[0, 1, 5].item(), 0)

    def test_reference_adapter_stays_frozen_and_policy_restores(self):
        class Model:
            def __init__(self):
                self.parameters = {
                    "lora.default.weight": torch.nn.Parameter(torch.ones(1)),
                    "lora.reference.weight": torch.nn.Parameter(
                        torch.ones(1), requires_grad=False
                    ),
                }
                self.adapter = "default"

            def set_adapter(self, adapter):
                self.adapter = adapter
                for key, parameter in self.parameters.items():
                    parameter.requires_grad_(f".{adapter}." in key)

            def named_parameters(self):
                return self.parameters.items()

        model = Model()
        with reference_policy(model, True):
            self.assertEqual(model.adapter, "reference")
            self.assertFalse(any(p.requires_grad for p in model.parameters.values()))
        self.assertEqual(model.adapter, "default")
        self.assertTrue(model.parameters["lora.default.weight"].requires_grad)
        self.assertFalse(model.parameters["lora.reference.weight"].requires_grad)


class CLIValidationTests(unittest.TestCase):
    def test_stage_specific_paper_defaults_and_ephemeral_profile(self):
        base = ["--model", "base", "--data", "data", "--output", "out"]
        sft = parse_args(base + ["--stage", "sft", "--no-save-final"])
        rl = parse_args(base + ["--stage", "rl", "--sft-checkpoint", "sft"])
        self.assertEqual(
            (sft.scheduler, sft.weight_decay, sft.gradient_accumulation_steps),
            ("linear", 0, 2),
        )
        self.assertFalse(sft.save_final)
        self.assertEqual(
            (rl.scheduler, rl.weight_decay, rl.gradient_accumulation_steps),
            ("cosine", 0.01, 1),
        )
        self.assertEqual(rl.group_size, 8)

    def test_fsdp_is_explicit_full_training(self):
        base = [
            "--stage",
            "sft",
            "--model",
            "base",
            "--data",
            "data",
            "--output",
            "out",
            "--fsdp",
        ]
        args = parse_args(base + ["--no-save-optimizer"])
        self.assertEqual(args.tuning, "full")
        self.assertTrue(args.fsdp)
        self.assertFalse(args.save_optimizer)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse_args(base + ["--tuning", "lora"])

    def test_generation_defaults_restore_after_error(self):
        class Model:
            def __init__(self):
                self.generation_config = object()

            def generate(self, **kwargs):
                raise RuntimeError("synthetic generation failure")

        model = Model()
        original = model.generation_config
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            generate_rollout(model, {}, object())
        self.assertIs(model.generation_config, original)

    def test_paper_defaults_and_explicit_lora(self):
        args = parse_args(
            ["--stage", "sft", "--model", "base", "--data", "data", "--output", "out"]
        )
        self.assertEqual(args.tuning, "full")
        self.assertEqual(args.max_image_tokens, 16384)
        self.assertEqual(args.learning_rate, 1e-6)
        self.assertEqual(args.group_size, 8)

    def test_rejects_behavior_logprob_sampling_mismatch(self):
        base = [
            "--stage",
            "rl",
            "--model",
            "base",
            "--data",
            "data",
            "--output",
            "out",
            "--sft-checkpoint",
            "sft",
        ]
        for option, value in [("--temperature", "0.8"), ("--top-p", "0.9")]:
            with self.subTest(option=option), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse_args(base + [option, value])

    @unittest.skipIf(
        importlib.util.find_spec("transformers") is None, "Transformers is required"
    )
    def test_rollout_does_not_inherit_pretrained_penalties(self):
        model = SimpleNamespace(
            generation_config=SimpleNamespace(
                repetition_penalty=1.05,
                top_k=20,
                top_p=0.8,
                bos_token_id=10,
                eos_token_id=[11, 12],
                bad_words_ids=[[13]],
            )
        )
        processor = SimpleNamespace(
            tokenizer=SimpleNamespace(bos_token_id=10, eos_token_id=11, pad_token_id=0)
        )
        config = rollout_generation_config(
            model, processor, SimpleNamespace(max_completion_tokens=128)
        )
        self.assertEqual(config.repetition_penalty, 1.0)
        self.assertEqual(config.top_k, 0)
        self.assertEqual(config.top_p, 1.0)
        self.assertEqual(config.temperature, 1.0)
        self.assertIsNone(config.bad_words_ids)
        self.assertEqual(config.eos_token_id, [11, 12])

    @unittest.skipIf(
        importlib.util.find_spec("transformers") is None, "Transformers is required"
    )
    def test_installed_generation_merge_is_sanitized_and_restores_base(self):
        from transformers import GenerationConfig
        from transformers.generation.utils import GenerationMixin

        class Base(GenerationMixin):
            def __init__(self):
                self.generation_config = GenerationConfig(
                    repetition_penalty=1.05,
                    temperature=0.1,
                    top_p=0.001,
                    top_k=1,
                    bad_words_ids=[[13]],
                    forced_bos_token_id=14,
                    custom_bad_setting=True,
                )

            def generate(self, **kwargs):
                config, unused = self._prepare_generation_config(
                    kwargs.pop("generation_config"), **kwargs
                )
                self.prepared = config
                self.unused = unused
                return config

        class Adapter:
            def __init__(self, base):
                self.base = base

            def get_base_model(self):
                return self.base

            def generate(self, **kwargs):
                return self.base.generate(**kwargs)

        base = Base()
        original = base.generation_config
        processor = SimpleNamespace(
            tokenizer=SimpleNamespace(bos_token_id=10, eos_token_id=11, pad_token_id=0)
        )
        clean = rollout_generation_config(
            base, processor, SimpleNamespace(max_completion_tokens=128)
        )
        result = generate_rollout(Adapter(base), {}, clean)
        self.assertEqual(result.repetition_penalty, 1.0)
        self.assertEqual(result.temperature, 1.0)
        self.assertEqual(result.top_p, 1.0)
        self.assertEqual(result.top_k, 0)
        self.assertIsNone(result.bad_words_ids)
        self.assertIsNone(result.forced_bos_token_id)
        self.assertFalse(hasattr(result, "custom_bad_setting"))
        self.assertNotIn("use_model_defaults", base.unused)
        self.assertIs(base.generation_config, original)


class RuntimeTests(unittest.TestCase):
    def test_exact_epoch_coverage_without_rank_padding_repeats(self):
        for length in (1, 7, 8, 9, 17, 57):
            for world in (1, 2, 8):
                order = runtime.epoch_order(length, 42, 0)
                offset, observed, steps = 0, [], 0
                while offset < length:
                    windows = [
                        runtime.plan_window(order, offset, world, rank, 2)
                        for rank in range(world)
                    ]
                    self.assertEqual(
                        len({window["microsteps"] for window in windows}), 1
                    )
                    for window in windows:
                        observed.extend(
                            index for index, valid in window["slots"] if valid
                        )
                    offset = windows[0]["next_offset"]
                    steps += 1
                self.assertEqual(sorted(observed), list(range(length)))
                self.assertEqual(steps, runtime.planned_sft_steps(length, world, 2, 1))

    def test_epoch_cursor_resumes_without_skips_or_repeats(self):
        order = runtime.epoch_order(57, 42, 2)
        first = runtime.plan_window(order, 0, 8, 3, 2)
        resumed = runtime.plan_window(
            runtime.epoch_order(57, 42, 2), first["next_offset"], 8, 3, 2
        )
        self.assertEqual(resumed["slots"], [(order[19], True), (order[27], True)])
        self.assertNotEqual(order, runtime.epoch_order(57, 42, 3))

    def test_cosine_linear_warmup_schedules(self):
        self.assertEqual(runtime.learning_rate_factor(0, 1000, "cosine"), 1)
        self.assertAlmostEqual(runtime.learning_rate_factor(500, 1000, "cosine"), 0.5)
        self.assertEqual(runtime.learning_rate_factor(1000, 1000, "cosine"), 0)
        self.assertEqual(runtime.learning_rate_factor(5, 100, "linear", 10), 0.5)
        self.assertEqual(runtime.learning_rate_factor(10, 100, "linear", 10), 1)

    def test_retention_keeps_latest_and_ignores_incomplete_or_final(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for name in ("checkpoint-1", "checkpoint-2", "checkpoint-3", "final"):
                runtime.atomic_json(output / name / "COMPLETE.json", {"step": 1})
            (output / ".checkpoint-4.incomplete").mkdir()
            runtime.atomic_json(
                output / "latest_checkpoint.json",
                {"path": str(output / "checkpoint-3")},
            )
            runtime.retain_checkpoints(output, 2)
            self.assertFalse((output / "checkpoint-1").exists())
            self.assertTrue((output / "final").exists())
            self.assertTrue((output / ".checkpoint-4.incomplete").exists())
            self.assertEqual(
                runtime.resolve_resume(output, "latest"),
                str((output / "checkpoint-3").resolve()),
            )
            with self.assertRaises(ValueError):
                runtime.resolve_resume(output, str(output / ".checkpoint-4.incomplete"))

    def test_resume_rejects_changed_labels_world_size_or_reference(self):
        saved = {"world_size": 8, "data_sha256": "one", "sft_checkpoint": "frozen-sft"}
        runtime.validate_resume(saved, dict(saved))
        for key, value in (
            ("world_size", 4),
            ("data_sha256", "two"),
            ("sft_checkpoint", "rl-policy"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                runtime.validate_resume(saved, {**saved, key: value})

    def test_resume_prunes_only_uncheckpointed_log_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            path.write_text('{"step":1}\n{"step":2}\n{"step":3}\n{"step":')
            runtime.truncate_step_logs(directory, 2)
            self.assertEqual(
                [json.loads(line)["step"] for line in path.read_text().splitlines()],
                [1, 2],
            )


@unittest.skipUnless(
    torch is not None and os.environ.get("INTERACTR1_TEST_FSDP") == "1",
    "Opt in with INTERACTR1_TEST_FSDP=1 under two-rank torchrun",
)
class FSDPDistributedTests(unittest.TestCase):
    def test_generation_reference_update_and_portable_checkpoint(self):
        """CPU/Gloo integration of AMP generation and portable checkpoints.

        INTERACTR1_TEST_FSDP=1 torchrun --standalone --nproc_per_node=2 \
          -m unittest discover -s tests -p test_grpo.py
        """
        from collections import namedtuple
        from functools import partial
        from torch.distributed.fsdp import (
            FullyShardedDataParallel as FSDP,
            FullStateDictConfig,
            StateDictType,
            MixedPrecision,
        )
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        from transformers import GenerationConfig

        Output = namedtuple("Output", "logits")

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)

            def forward(self, value):
                return self.linear(value).tanh()

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(10, 4)
                self.block = Block()
                self.head = torch.nn.Linear(4, 10)
                self.generation_config = GenerationConfig(repetition_penalty=1.05)

            def forward(self, input_ids, logits_to_keep=0, **kwargs):
                logits = self.head(self.block(self.embedding(input_ids)))
                return Output(logits[:, -logits_to_keep:] if logits_to_keep else logits)

            def generate(self, input_ids, generation_config, synced_gpus, **kwargs):
                assert generation_config.repetition_penalty == 1.0
                for _ in range(3):
                    tokens = self(input_ids).logits[:, -1].argmax(-1, keepdim=True)
                    input_ids = torch.cat((input_ids, tokens), -1)
                return input_ids

        device_type = os.environ.get("INTERACTR1_TEST_DEVICE", "cpu")
        device = (
            torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
            if device_type == "cuda"
            else torch.device("cpu")
        )
        if device.type == "cuda":
            torch.cuda.set_device(device)
        created_group = not torch.distributed.is_initialized()
        if created_group:
            torch.distributed.init_process_group(
                "nccl" if device.type == "cuda" else "gloo"
            )
        try:
            torch.manual_seed(7)
            raw = Tiny()
            initial = {key: value.clone() for key, value in raw.state_dict().items()}
            raw_ref = Tiny()
            raw_ref.load_state_dict(initial)
            raw_ref.requires_grad_(False)
            wrap = partial(transformer_auto_wrap_policy, transformer_layer_cls={Block})
            precision = MixedPrecision(
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.float32,
            )
            policy = FSDP(
                raw,
                auto_wrap_policy=wrap,
                use_orig_params=True,
                device_id=device,
                mixed_precision=precision,
            )
            reference = FSDP(
                raw_ref,
                auto_wrap_policy=wrap,
                use_orig_params=True,
                device_id=device,
                mixed_precision=precision,
            )
            optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
            lr_factor = lambda step: runtime.learning_rate_factor(step, 4, "cosine")
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
            inputs = {"input_ids": torch.tensor([[1, 2, 3, 4]], device=device)}
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                before = response_logps(reference, inputs, 2).clone()
                wrapped_logits = policy(**inputs).logits.clone()
                for mode in ("root", "full"):
                    cache = (
                        torch.autocast(
                            device.type, dtype=torch.bfloat16, cache_enabled=False
                        )
                        if mode == "full"
                        else contextlib.nullcontext()
                    )
                    with cache, fsdp_generation_context(policy, mode) as actor:
                        unwrapped_logits = actor(**inputs).logits.clone()
                        generated = generate_rollout(
                            actor,
                            inputs,
                            GenerationConfig(repetition_penalty=1.0),
                            synced_gpus=mode == "root",
                        )
                    torch.testing.assert_close(
                        unwrapped_logits, wrapped_logits, rtol=0, atol=0
                    )
                    self.assertEqual(generated.shape, (1, 7))
                with self.assertRaisesRegex(RuntimeError, "synthetic"):
                    with fsdp_generation_context(policy, "full") as actor:
                        actor(**inputs)
                        raise RuntimeError("synthetic rollout failure")
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logps = response_logps(policy, inputs, 2)
            (-logps.mean()).backward()
            norm = policy.clip_grad_norm_(5.0)
            self.assertGreater(norm.item(), 0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            self.assertTrue(
                all(
                    value.dtype == torch.float32
                    for state in optimizer.state.values()
                    for key, value in state.items()
                    if key != "step"
                )
            )
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                torch.testing.assert_close(response_logps(reference, inputs, 2), before)
                expected = policy(**inputs).logits.detach().clone()
            with FSDP.state_dict_type(
                policy,
                StateDictType.FULL_STATE_DICT,
                # CPU->CPU offload in torch2.10 can invalidate
                # flat storage; CUDA/HIP tests use the real
                # training offload path and CPU tests do not.
                FullStateDictConfig(
                    offload_to_cpu=device.type == "cuda", rank0_only=True
                ),
            ):
                checkpoint = policy.state_dict()
            if torch.distributed.get_rank() == 0:
                reloaded = Tiny()
                reloaded.load_state_dict(checkpoint)
                reloaded.to(device)
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    torch.testing.assert_close(reloaded(**inputs).logits, expected)
                self.assertFalse(
                    torch.equal(checkpoint["head.weight"], initial["head.weight"])
                )
                checkpoint = {
                    key: value.detach().cpu().clone()
                    for key, value in checkpoint.items()
                }
            # Compose the actual per-rank optimizer/RNG restore with a fresh
            # FSDP instance, then prove its next stochastic update matches an
            # uninterrupted run, rather than testing those pieces separately.
            payload = [checkpoint if torch.distributed.get_rank() == 0 else None]
            torch.distributed.broadcast_object_list(payload, src=0, device=device)
            checkpoint = payload[0]
            rank = torch.distributed.get_rank()
            config = {
                "stage": "sft",
                "tuning": "full",
                "fsdp": True,
                "world_size": torch.distributed.get_world_size(),
                "data_sha256": "fixture",
            }
            cursor = {
                "step": 1,
                "epoch": 0,
                "offset": 2,
                "examples_seen": 2,
                "sample_visits": 2,
                "elapsed_seconds": 0.0,
            }
            with tempfile.TemporaryDirectory() as directory:
                checkpoint_path = Path(directory)
                runtime.atomic_json(checkpoint_path / "training_config.json", config)
                runtime.atomic_json(
                    checkpoint_path / "COMPLETE.json", {"resumable": True, "step": 1}
                )
                runtime.atomic_torch_save(
                    checkpoint_path / f"training_state.rank{rank:05d}.pt",
                    {
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "rng": runtime.capture_rng(),
                        "cursor": cursor,
                        "world_size": config["world_size"],
                        "rank": rank,
                    },
                )
                stochastic_inputs = {
                    "input_ids": torch.randint(0, 10, (1, 4), device=device)
                }
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    loss = -response_logps(policy, stochastic_inputs, 2).mean()
                loss.backward()
                policy.clip_grad_norm_(5.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                    uninterrupted = policy(**inputs).logits.clone()
                resumed_raw = Tiny()
                resumed_raw.load_state_dict(checkpoint)
                resumed_model = FSDP(
                    resumed_raw,
                    auto_wrap_policy=wrap,
                    use_orig_params=True,
                    device_id=device,
                    mixed_precision=precision,
                )
                resumed_optimizer = torch.optim.AdamW(
                    resumed_model.parameters(), lr=1e-3
                )
                resumed_scheduler = torch.optim.lr_scheduler.LambdaLR(
                    resumed_optimizer, lr_factor
                )
                restored_cursor = _restore_checkpoint(
                    resumed_optimizer,
                    resumed_scheduler,
                    SimpleNamespace(process_index=rank),
                    SimpleNamespace(resume_checkpoint=str(checkpoint_path), fsdp=True),
                    config,
                )
                self.assertEqual(restored_cursor, cursor)
                resumed_inputs = {
                    "input_ids": torch.randint(0, 10, (1, 4), device=device)
                }
                torch.testing.assert_close(
                    resumed_inputs["input_ids"],
                    stochastic_inputs["input_ids"],
                    rtol=0,
                    atol=0,
                )
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    resumed_loss = -response_logps(
                        resumed_model, resumed_inputs, 2
                    ).mean()
                resumed_loss.backward()
                resumed_model.clip_grad_norm_(5.0)
                resumed_optimizer.step()
                resumed_scheduler.step()
                resumed_optimizer.zero_grad(set_to_none=True)
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                    torch.testing.assert_close(
                        resumed_model(**inputs).logits, uninterrupted, rtol=0, atol=0
                    )
                self.assertEqual(
                    resumed_scheduler.get_last_lr(), scheduler.get_last_lr()
                )
            torch.distributed.barrier()
        finally:
            if created_group:
                torch.distributed.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
